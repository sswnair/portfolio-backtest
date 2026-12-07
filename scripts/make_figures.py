"""Write the figures in docs/ as standalone SVG files, from a run's output.

    portfolio-backtest run --live                      writes output/
    python scripts/make_figures.py                     reads output/, writes docs/live.svg, growth.svg, hindsight.svg
    python scripts/make_figures.py --run X --out Y     reads X, writes to Y

The figures use plain colors and no scripts, so they show the same anywhere
an image does, the README on GitHub included. live.svg needs a run with
--live; the other two come from any run.
"""

from __future__ import annotations

import argparse
import html
import math
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
WIDTH = 808
COLORS = {"Equal weight": "#2a78d6", "Minimum variance": "#eb6834", "Maximum Sharpe": "#1baf7a", "Risk parity": "#eda100", "S&P 500": "#52514e"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#ecebe7"
STYLE = f"""<style>
text {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; }}
.title {{ font-size: 15px; font-weight: 600; fill: {INK}; }}
.legend-text {{ font-size: 13px; fill: {MUTED}; }}
.chart text {{ font-size: 12px; }}
.chart .axis {{ fill: {MUTED}; }}
.chart .value {{ fill: {INK}; }}
.chart .grid {{ stroke: {GRID}; stroke-width: 1; }}
.chart .base {{ stroke: #c9c5b9; stroke-width: 1; }}
</style>"""


def minus(text: str) -> str:
    return text.replace("-", "−")


def day(date) -> str:
    date = pd.Timestamp(date)
    return f"{date:%B} {date.day}, {date.year}"


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / count
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.ceil(lo / step) * step
    return [round(start + i * step, 10) for i in range(int((hi - start) / step + 1e-9) + 1)]


def page(title: str, legend: list[tuple[str, str, str]], chart: str, chart_height: int) -> str:
    """The frame every figure shares: a title, a legend row and the chart below them."""
    height = 76 + chart_height + 20
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{html.escape(title)}">',
        STYLE,
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="38" class="title">{html.escape(title)}</text>',
    ]
    x = 24.0
    for kind, color, name in legend:
        if kind == "box":
            parts.append(f'<rect x="{x:.1f}" y="57" width="12" height="12" rx="3" fill="{color}"/>')
            x += 18
        else:
            dash = ' stroke-dasharray="5 4"' if kind == "dash" else ""
            parts.append(f'<line x1="{x:.1f}" x2="{x + 18:.1f}" y1="63" y2="63" stroke="{color}" stroke-width="2.5"{dash}/>')
            x += 24
        parts.append(f'<text x="{x:.1f}" y="67" class="legend-text">{html.escape(name)}</text>')
        x += 7.2 * len(name) + 20
    parts.append(f'<svg x="24" y="76" width="760" height="{chart_height}" viewBox="0 0 760 {chart_height}" class="chart" overflow="visible">')
    parts.append(chart)
    parts.append("</svg></svg>")
    return "\n".join(parts) + "\n"


def lines(frame: pd.DataFrame, fmt, ticks, axis_labels, height: int = 300, log: bool = False, end_fmt=None) -> str:
    """One line per column over the frame's index, labeled at the right end."""
    end_fmt = end_fmt or fmt
    left, right, top, bottom = 56, 150, 10, 30
    f = np.log if log else (lambda v: v)
    values = frame.to_numpy(dtype=float)
    lo, hi = float(np.nanmin(f(values))), float(np.nanmax(f(values)))
    pad = (hi - lo) * 0.06 or 0.01
    lo, hi = lo - pad, hi + pad
    plot_w, plot_h, n = 760 - left - right, height - top - bottom, len(frame)

    def x(i):
        return left + plot_w * i / max(n - 1, 1)

    def y(v):
        return top + plot_h * (1 - (f(v) - lo) / (hi - lo))

    parts = []
    for t in ticks:
        if lo <= f(t) <= hi:
            parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>')
            parts.append(f'<text x="{left - 8}" y="{y(t) + 4:.1f}" class="axis" text-anchor="end">{minus(fmt(t))}</text>')
    for i, text in axis_labels:
        parts.append(f'<text x="{x(i):.1f}" y="{height - 8}" class="axis" text-anchor="middle">{text}</text>')
    ends = []
    for name in frame.columns:
        v = frame[name].to_numpy(dtype=float)
        points = " ".join(f"{x(i):.1f},{y(val):.1f}" for i, val in enumerate(v))
        dash = ' stroke-dasharray="5 4"' if name == "S&P 500" else ""
        parts.append(f'<polyline points="{points}" fill="none" stroke="{COLORS[name]}" stroke-width="2" stroke-linejoin="round"{dash}/>')
        ends.append([y(v[-1]), name, v[-1]])
    ends.sort()
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 14)
    for yy, name, last in ends:
        parts.append(f'<circle cx="{x(n - 1):.1f}" cy="{y(last):.1f}" r="4" fill="{COLORS[name]}" stroke="#ffffff" stroke-width="2"/>')
        parts.append(f'<line x1="{x(n - 1) + 5:.1f}" x2="{x(n - 1) + 12:.1f}" y1="{y(last):.1f}" y2="{yy:.1f}" stroke="{COLORS[name]}" stroke-width="1"/>')
        parts.append(f'<text x="{x(n - 1) + 15:.1f}" y="{yy + 4:.1f}" class="value">{html.escape(name)} {minus(end_fmt(last))}</text>')
    return "\n".join(parts)


def live_figure(values: pd.DataFrame) -> str:
    gains = values - 1.0
    labels, last_x = [], -1e9
    for i, d in enumerate(gains.index):
        if i == 0 or d.month != gains.index[i - 1].month:
            xx = 56 + (760 - 56 - 150) * i / max(len(gains) - 1, 1)
            if xx - last_x > 60:
                labels.append((i, f"{d:%b} {d.day}" if i == 0 else f"{d:%b}"))
                last_x = xx
    lo, hi = float(gains.min().min()), float(gains.max().max())
    ticks = nice_ticks(lo, hi)
    chart = lines(gains, lambda v: f"{v * 100:+.1f}%" if v else "0%", ticks, labels, height=300)
    legend = [("line", COLORS[n], n) for n in gains.columns if n != "S&P 500"] + [("dash", COLORS["S&P 500"], "S&P 500")]
    title = f"Return since {day(gains.index[0])}, tracked daily to {day(gains.index[-1])}"
    return page(title, legend, chart, 300)


def growth_figure(monthly: pd.DataFrame) -> str:
    wealth = (1 + monthly).cumprod()
    start = monthly.index[0] - pd.offsets.MonthEnd(1)
    wealth = pd.concat([pd.DataFrame(1.0, index=[start], columns=wealth.columns), wealth])
    top = float(wealth.max().max())
    ticks = [t for t in (1, 2, 3, 5, 7, 10, 15, 20) if t <= top * 1.05]
    years = sorted({d.year for d in wealth.index})
    labels = [(next(i for i, d in enumerate(wealth.index) if d.year == yr), str(yr)) for yr in years[1::2]]
    chart = lines(wealth, lambda v: f"${v:g}", ticks, labels, height=320, log=True, end_fmt=lambda v: f"${v:.2f}")
    legend = [("line", COLORS[n], n) for n in wealth.columns if n != "S&P 500"] + [("dash", COLORS["S&P 500"], "S&P 500")]
    title = f"Growth of $1, {monthly.index[0]:%B %Y} to {monthly.index[-1]:%B %Y}, after costs, log scale"
    return page(title, legend, chart, 320)


def hindsight_figure(out_of_sample: pd.Series, hindsight: pd.Series) -> str:
    left, right, row_h, top = 140, 60, 20, 6
    names = [n for n in out_of_sample.index if n != "S&P 500"]
    vals = [*out_of_sample[names], *hindsight[names]]
    hi = max(vals) * 1.12
    plot_w = 760 - left - right
    height = top + len(names) * (2 * row_h + 10) + 26

    def x(v):
        return left + plot_w * v / hi

    parts = []
    for t in nice_ticks(0, hi, 5):
        if t <= hi:
            parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{height - 22}" class="grid"/>')
            parts.append(f'<text x="{x(t):.1f}" y="{height - 6}" class="axis" text-anchor="middle">{t:.1f}</text>')
    for g, name in enumerate(names):
        y0 = top + g * (2 * row_h + 10)
        parts.append(f'<text x="{left - 10}" y="{y0 + row_h + 4:.1f}" class="axis" text-anchor="end">{html.escape(name)}</text>')
        for k, (value, color) in enumerate(((out_of_sample[name], COLORS[name]), (hindsight[name], "#c9c5b9"))):
            yy = y0 + k * row_h + 2
            parts.append(f'<rect x="{left}" y="{yy}" width="{max(x(value) - left, 1):.1f}" height="{row_h - 5}" rx="3" fill="{color}"/>')
            parts.append(f'<text x="{x(value) + 5:.1f}" y="{yy + row_h / 2 + 2:.1f}" class="value">{value:.2f}</text>')
    parts.append(f'<line x1="{left}" x2="{left}" y1="{top}" y2="{height - 22}" class="base"/>')
    title = "Sharpe ratio out of sample, after costs, against the same rules with hindsight"
    legend = [("box", COLORS["Equal weight"], "Out of sample, in each strategy's color"), ("box", "#c9c5b9", "With hindsight")]
    return page(title, legend, "\n".join(parts), height)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=pathlib.Path, default=ROOT / "output", help="the output folder of a run")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    monthly = pd.read_csv(args.run / "monthly_returns.csv", index_col=0, parse_dates=True)
    summary = pd.read_csv(args.run / "summary.csv", index_col=0)
    hindsight = pd.read_csv(args.run / "summary_in_hindsight.csv", index_col=0)
    figures = {"growth": growth_figure(monthly), "hindsight": hindsight_figure(summary["sharpe"], hindsight["sharpe"])}
    live_file = args.run / "live_values.csv"
    if live_file.exists():
        figures["live"] = live_figure(pd.read_csv(live_file, index_col=0, parse_dates=True))
    for name, text in figures.items():
        target = args.out / f"{name}.svg"
        target.write_text(text, encoding="utf-8")
        print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
