"""Shared fixtures. The path line lets `pytest` run straight from a checkout."""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def sample():
    from portfolio_backtest.data import load_dataset

    return load_dataset()
