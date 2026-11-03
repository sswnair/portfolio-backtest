"""Writes data/sample from real downloads.

    SEC_USER_AGENT="Your Name you@example.com" python scripts/make_sample.py

Downloads every source into data/cache/ (or reads it from there), builds the
monthly dataset and saves it to data/sample/, so `portfolio-backtest run
--sample` and the tests run offline on real data.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_backtest.data import SAMPLE_DIR, build_dataset, save_dataset  # noqa: E402


def main() -> None:
    dataset = build_dataset(ROOT / "data" / "cache")
    save_dataset(dataset, SAMPLE_DIR)
    r = dataset.returns
    print(f"{r.shape[1]} stocks, {r.index[0]:%b %Y} to {r.index[-1]:%b %Y}, factors to {dataset.factors.index[-1]:%b %Y}")
    print(dataset.universe.to_string(index=False))


if __name__ == "__main__":
    main()
