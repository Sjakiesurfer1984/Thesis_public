"""Data source configuration: where the training data comes from.

The data source is an experiment-level concern (different experiments may
run on different universes) but is logically separate from the experimental
schedule. So it lives in its own config object, loaded from a section of
the experiment YAML.

Two source types:
  - synthetic: generated random-walk universe with a real business-day
    DatetimeIndex starting at start_date. Giving synthetic data a real
    calendar (rather than an integer 0..num_days-1 RangeIndex) means
    DataModule's date-bounded train/val/test slicing works identically
    for synthetic and real data, with no special-casing anywhere.
  - yahoofinance: downloads OHLCV via yfinance. Specifies the ticker list
    (inline, or read from tickers_file for large universes such as the
    full S&P 500) and the date range.

The train_unit asks the data source for a dict[ticker -> OHLCV DataFrame].
It does not know or care which source produced it. The universe size is
len(returned_dict), derived from the data, never configured.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class SyntheticDataConfig:
    """Synthetic random-walk universe. For plumbing tests only.

    start_date anchors a real business-day calendar onto the generated
    series (see synthetic.py), so the same date-bounded DataModule logic
    used for real data works unchanged for synthetic data.
    """
    type: str = "synthetic"
    num_tickers: int = 10
    num_days: int = 300
    start_date: str = "2018-01-01"


@dataclass(frozen=True)
class YahooFinanceDataConfig:
    """yfinance OHLCV download. For real experiments.

    tickers_file: optional path to a text file with one ticker per line.
    Used for large universes (e.g. the full ~250-300 stock S&P 500 survivor
    list) where inlining the list in YAML would be unwieldy. If both
    `tickers` and `tickers_file` are given, they are combined and
    de-duplicated.
    """
    type: str = "yahoofinance"
    tickers: tuple = ()
    tickers_file: Optional[str] = None
    start_date: str = "2020-01-01"
    end_date: str = "2025-12-31"


DataSourceConfig = SyntheticDataConfig | YahooFinanceDataConfig


def _read_tickers_file(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def load_data_source_config(raw: dict) -> DataSourceConfig:
    """Parse the 'data_source' section of an experiment YAML."""
    if not raw:
        return SyntheticDataConfig()  # default fallback

    source_type = raw.get("type", "synthetic")

    if source_type == "synthetic":
        return SyntheticDataConfig(
            num_tickers=int(raw.get("num_tickers", 10)),
            num_days=int(raw.get("num_days", 300)),
            start_date=str(raw.get("start_date", "2018-01-01")),
        )

    if source_type == "yahoofinance":
        tickers = list(raw.get("tickers", []))
        tickers_file = raw.get("tickers_file")
        if tickers_file:
            tickers = sorted(set(tickers) | set(_read_tickers_file(tickers_file)))
        return YahooFinanceDataConfig(
            tickers=tuple(tickers),
            tickers_file=tickers_file,
            start_date=str(raw.get("start_date", "2020-01-01")),
            end_date=str(raw.get("end_date", "2025-12-31")),
        )

    raise ValueError(f"unknown data source type: {source_type!r}")










