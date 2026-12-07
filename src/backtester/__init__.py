"""backtester: an honest backtesting engine for systematic trading strategies."""

from . import metrics
from .data import load_csv, load_yahoo, synthetic_prices
from .engine import BacktestResult, compare, run_backtest
from .strategies import (
    BuyAndHold,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    Strategy,
    VolatilityTarget,
)
from .validation import WalkForwardResult, grid_search, walk_forward

__all__ = [
    "BacktestResult",
    "BuyAndHold",
    "MeanReversion",
    "Momentum",
    "MovingAverageCrossover",
    "Strategy",
    "VolatilityTarget",
    "WalkForwardResult",
    "compare",
    "grid_search",
    "load_csv",
    "load_yahoo",
    "metrics",
    "run_backtest",
    "synthetic_prices",
    "walk_forward",
]

__version__ = "0.1.0"
