"""Command line interface.

    portfolio-backtest run --sample                the sample data in data/sample, offline
    portfolio-backtest download                    fetch every source into data/cache
    portfolio-backtest run                         build the data from data/cache and run

Run any command with --help for its options.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from . import __version__
from .backtest import Settings
from .data import SAMPLE_DIR, Period, build_dataset, load_dataset, validate
from .pipeline import analyze
from .report import label, num, pct, write_outputs

EXIT_OK, EXIT_ERROR = 0, 1


def _settings(args) -> Settings:
    return Settings(window=args.window, cap=args.cap, cost_bp=args.cost_bp, shrink=not args.no_shrink)


def cmd_download(args) -> int:
    dataset = build_dataset(args.cache, refresh=args.refresh)
    validate(dataset)
    r = dataset.returns
    print(f"Cached every source in {args.cache}: {r.shape[1]} stocks, {r.index[0]:%b %Y} to {r.index[-1]:%b %Y}.")
    return EXIT_OK


def cmd_run(args) -> int:
    if args.sample:
        dataset = load_dataset(SAMPLE_DIR)
    else:
        dataset = build_dataset(args.cache, Period())
        validate(dataset)
    analysis = analyze(dataset, _settings(args))
    path = write_outputs(analysis, args.out)

    s = analysis.summary
    print(f"\n{len(analysis.months)} months, {analysis.months[0]:%b %Y} to {analysis.months[-1]:%b %Y}, net of {args.cost_bp:g}bp costs")
    print(f"  {'':<18}{'CAGR':>8}{'Vol':>8}{'Sharpe':>8}{'Max DD':>9}{'Beta':>7}{'Alpha':>8}{'t':>7}")
    for name in s.index:
        reg = analysis.regressions.loc[name]
        print(
            f"  {label(name):<18}{pct(s.loc[name, 'cagr']):>8}{pct(s.loc[name, 'volatility']):>8}{num(s.loc[name, 'sharpe']):>8}"
            f"{pct(s.loc[name, 'max_drawdown']):>9}{num(s.loc[name, 'beta']):>7}{pct(reg['alpha'], 1, sign=True):>8}{num(reg['alpha_t']):>7}"
        )
    print(f"\nReport: {path}")
    return EXIT_OK


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="portfolio-backtest", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cache", type=pathlib.Path, default=pathlib.Path("data/cache"), help="where raw downloads are kept (default data/cache)")

    dl = sub.add_parser("download", parents=[common], help="download every source into the cache")
    dl.add_argument("--refresh", action="store_true", help="download again even if the files are cached")
    dl.set_defaults(func=cmd_download)

    run = sub.add_parser("run", parents=[common], help="run the backtest and write the report")
    run.add_argument("--sample", action="store_true", help="use data/sample instead of the cache, offline")
    run.add_argument("--out", type=pathlib.Path, default=pathlib.Path("output"), help="folder for the report and CSV files (default output)")
    run.add_argument("--window", type=int, default=36, help="months behind each estimate (default 36)")
    run.add_argument("--cap", type=float, default=0.10, help="largest weight in one stock (default 0.10)")
    run.add_argument("--cost-bp", type=float, default=10.0, help="trading cost in basis points of value traded (default 10)")
    run.add_argument("--no-shrink", action="store_true", help="use the sample covariance matrix instead of Ledoit-Wolf")
    run.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, RuntimeError, FileNotFoundError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
