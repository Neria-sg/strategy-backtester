"""Price data: CSV files, Yahoo Finance, or synthetic series for testing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_csv(path: str | Path, date_col: str = "Date", price_col: str = "Close") -> pd.Series:
    """Load a daily price series from a CSV file (e.g. downloaded from Yahoo Finance or Stooq)."""
    df = pd.read_csv(path, parse_dates=[date_col])
    series = df.set_index(date_col)[price_col].sort_index().dropna()
    series.name = Path(path).stem
    return series


def load_yahoo(ticker: str, start: str = "2005-01-01", end: str | None = None) -> pd.Series:
    """Download adjusted daily closes with yfinance (pip install yfinance)."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("load_yahoo needs yfinance: pip install yfinance") from exc
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # recent yfinance versions return one column per ticker
        close = close.iloc[:, 0]
    close = close.dropna()
    close.name = ticker
    return close


def synthetic_prices(
    n_days: int = 252 * 15,
    annual_drift: float = 0.06,
    annual_vol: float = 0.18,
    trend_strength: float = 0.0,
    trend_halflife: int = 126,
    start_price: float = 100.0,
    seed: int | None = None,
) -> pd.Series:
    """Business-day price series.

    trend_strength = 0 gives a pure random walk with drift: past prices say
    nothing about the future, so no strategy should beat it after costs.

    trend_strength > 0 adds a hidden, slowly changing drift (annualised standard
    deviation = trend_strength, half-life = trend_halflife days). The market then
    has multi-month trends, which trend-following strategies can genuinely exploit.
    """
    rng = np.random.default_rng(seed)
    daily_vol = annual_vol / np.sqrt(252)
    phi = 0.5 ** (1 / trend_halflife)
    drift_shocks = rng.standard_normal(n_days) * trend_strength * np.sqrt(1 - phi**2)
    hidden = np.empty(n_days)
    hidden[0] = rng.standard_normal() * trend_strength
    for t in range(1, n_days):
        hidden[t] = phi * hidden[t - 1] + drift_shocks[t]
    returns = (annual_drift + hidden) / 252 + rng.standard_normal(n_days) * daily_vol
    dates = pd.bdate_range("2010-01-01", periods=n_days + 1)
    prices = start_price * np.exp(np.concatenate([[0.0], np.cumsum(returns)]))
    return pd.Series(prices, index=dates, name="synthetic")
