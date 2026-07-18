"""Data source configuration: where the training data comes from.

The data source is an experiment-level concern (different experiments may
run on different universes) but is logically separate from the experimental
schedule, so it lives in its own config object, loaded from a section of the
experiment YAML.

One source type:
  - yahoofinance: downloads OHLCV via yfinance. Specifies the ticker list
    (inline, or read from tickers_file for large universes such as the full
    S&P 500 survivor set) and the date range.

The train_unit asks the data source for a dict[ticker -> OHLCV DataFrame].
It does not know or care how the data was produced. The universe size is
len(returned_dict), derived from the data, never configured.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class YahooFinanceDataConfig:
    """yfinance OHLCV download.

    tickers_file: optional path to a text file with one ticker per line.
    Used for large universes (e.g. the full ~250-300 stock S&P 500 survivor
    list) where inlining the list in YAML would be unwieldy. If both
    `tickers` and `tickers_file` are given, they are combined and
    de-duplicated.
    """
    type: str = "yahoofinance"
    tickers: tuple = ()
    tickers_file: Optional[str] = None
    start_date: str = "2018-01-01"
    end_date: str = "2022-12-31"


@dataclass(frozen=True)
class ParquetPanelDataConfig:
    """Local parquet survivor panel (the production data source).

    Reads a single rectangular OHLCV panel keyed by permno and date, as
    produced by the WRDS survivor pull and filter. The panel is the
    authoritative production universe (the ~537 survivor-filtered S&P 500
    stocks, 2014-2024), so unlike the yfinance source it hits no network and
    is fully deterministic.

    panel_path:
        Path to the combined survivor panel parquet.
    constituents_path:
        Optional path to a permno -> ticker mapping parquet. When present,
        universe keys are human-readable tickers; when absent, the permno is
        used as a string key. Either way the stock identity is stable.
    start_date, end_date:
        Inclusive date bounds. The panel may be pre-trimmed to these, but the
        loader applies them again so a config can train on a sub-window
        without a separate file.
    """
    type: str = "parquet_panel"
    panel_path: str = ""
    constituents_path: Optional[str] = None
    start_date: str = "2014-01-01"
    end_date: str = "2024-12-31"
    max_stocks: Optional[int] = None  # cap universe for fast local plumbing tests


# Union of supported source configs. Downstream type hints (load_universe,
# etc.) stay stable as further sources are added.
DataSourceConfig = YahooFinanceDataConfig | ParquetPanelDataConfig


def _read_tickers_file(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def load_data_source_config(raw: dict) -> DataSourceConfig:
    """Parse the 'data_source' section of an experiment YAML."""
    if not raw:
        raise ValueError("no data_source config provided")

    source_type = raw.get("type", "yahoofinance")

    if source_type == "parquet_panel":
        panel_path = raw.get("panel_path")
        if not panel_path:
            raise ValueError("parquet_panel data source requires 'panel_path'")
        return ParquetPanelDataConfig(
            panel_path=str(panel_path),
            constituents_path=(str(raw["constituents_path"])
                               if raw.get("constituents_path") else None),
            start_date=str(raw.get("start_date", "2014-01-01")),
            end_date=str(raw.get("end_date", "2024-12-31")),
            max_stocks=(int(raw["max_stocks"]) if raw.get("max_stocks") else None),
        )

    if source_type == "yahoofinance":
        tickers = list(raw.get("tickers", []))
        tickers_file = raw.get("tickers_file")
        if tickers_file:
            tickers = sorted(set(tickers) | set(_read_tickers_file(tickers_file)))
        return YahooFinanceDataConfig(
            tickers=tuple(tickers),
            tickers_file=tickers_file,
            start_date=str(raw.get("start_date", "2018-01-01")),
            end_date=str(raw.get("end_date", "2022-12-31")),
        )

    raise ValueError(f"unknown data source type: {source_type!r}")
