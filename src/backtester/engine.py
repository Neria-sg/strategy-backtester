"""Vectorised backtest engine.

Two rules keep the results honest:
1. No look-ahead: a position computed with the close of day t is applied to the
   return from t to t+1 (positions are shifted by one day).
2. Trading is not free: every change in position pays a cost in basis points
   (commission + bid-ask spread + slippage).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import metrics
from .strategies import Strategy


@dataclass
class BacktestResult:
    strategy: str
    returns: pd.Series  # daily strategy returns, after costs
    positions: pd.Series  # position actually held each day
    gross_returns: pd.Series  # before costs
    costs: pd.Series
    stats: dict[str, float] = field(default_factory=dict)

    @property
    def equity(self) -> pd.Series:
        return metrics.equity_curve(self.returns)

    @property
    def drawdown(self) -> pd.Series:
        return metrics.drawdown_series(self.returns)

    def __str__(self) -> str:
        lines = [f"{self.strategy}"]
        for key, value in self.stats.items():
            fmt = f"{value:.2%}" if key in {"CAGR", "Volatility", "Max drawdown", "Hit rate", "Exposure"} else f"{value:.2f}"
            lines.append(f"  {key:<13}{fmt}")
        return "\n".join(lines)


def run_backtest(prices: pd.Series, strategy: Strategy, cost_bps: float = 5.0) -> BacktestResult:
    """Backtest `strategy` on a daily price series.

    cost_bps: cost per unit of position traded, in basis points (5 bps = 0.05%).
    """
    prices = prices.dropna().astype(float)
    if len(prices) < 2:
        raise ValueError("need at least two prices")

    target = strategy.positions(prices).reindex(prices.index).fillna(0.0)
    held = target.shift(1).fillna(0.0)  # rule 1: trade tomorrow on today's signal

    asset_returns = prices.pct_change().fillna(0.0)
    gross = held * asset_returns
    costs = held.diff().abs().fillna(held.abs()) * cost_bps / 10_000  # rule 2
    net = gross - costs

    # drop the first day, where no return can be earned yet
    net, gross, costs, held = net.iloc[1:], gross.iloc[1:], costs.iloc[1:], held.iloc[1:]
    name = getattr(strategy, "name", type(strategy).__name__)
    return BacktestResult(
        strategy=name,
        returns=net,
        positions=held,
        gross_returns=gross,
        costs=costs,
        stats=metrics.summary(net, held),
    )


def compare(prices: pd.Series, strategies: list[Strategy], cost_bps: float = 5.0) -> pd.DataFrame:
    """Run several strategies on the same data and return a table of statistics."""
    rows = {}
    for strat in strategies:
        result = run_backtest(prices, strat, cost_bps)
        rows[repr(strat) if result.strategy in rows else result.strategy] = result.stats
    return pd.DataFrame(rows).T
