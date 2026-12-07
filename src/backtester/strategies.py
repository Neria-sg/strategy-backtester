"""Trading strategies.

Each strategy turns a price series into a *target position* for each day:
+1 = fully long, 0 = flat, -1 = fully short (values in between are allowed).
The position decided with the close of day t is only held from day t+1:
the engine applies that delay, so strategies can use all data up to and including t.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class Strategy:
    name = "strategy"

    def positions(self, prices: pd.Series) -> pd.Series:  # pragma: no cover - interface
        raise NotImplementedError

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in vars(self).items())
        return f"{type(self).__name__}({params})"


@dataclass(repr=False)
class BuyAndHold(Strategy):
    name = "Buy & Hold"

    def positions(self, prices: pd.Series) -> pd.Series:
        return pd.Series(1.0, index=prices.index)


@dataclass(repr=False)
class MovingAverageCrossover(Strategy):
    """Long when the fast moving average is above the slow one, otherwise flat (or short)."""

    fast: int = 50
    slow: int = 200
    allow_short: bool = False
    name = "MA crossover"

    def __post_init__(self) -> None:
        if not 0 < self.fast < self.slow:
            raise ValueError("need 0 < fast < slow")

    def positions(self, prices: pd.Series) -> pd.Series:
        fast_ma = prices.rolling(self.fast).mean()
        slow_ma = prices.rolling(self.slow).mean()
        down = -1.0 if self.allow_short else 0.0
        pos = pd.Series(np.where(fast_ma > slow_ma, 1.0, down), index=prices.index)
        return pos.where(slow_ma.notna(), 0.0)


@dataclass(repr=False)
class Momentum(Strategy):
    """Time-series momentum: long if the price is higher than `lookback` days ago.

    `skip` ignores the most recent days, a classic trick because very short-term
    returns tend to reverse.
    """

    lookback: int = 252
    skip: int = 21
    allow_short: bool = False
    name = "Momentum"

    def positions(self, prices: pd.Series) -> pd.Series:
        past_return = prices.shift(self.skip) / prices.shift(self.lookback) - 1
        down = -1.0 if self.allow_short else 0.0
        pos = pd.Series(np.where(past_return > 0, 1.0, down), index=prices.index)
        return pos.where(past_return.notna(), 0.0)


@dataclass(repr=False)
class MeanReversion(Strategy):
    """Bollinger-band mean reversion.

    z = (price - rolling mean) / rolling std.
    Buy when z < -entry (price unusually low), sell short when z > +entry,
    close the position once z comes back inside +/- exit.
    """

    window: int = 20
    entry: float = 2.0
    exit: float = 0.5
    name = "Mean reversion"

    def positions(self, prices: pd.Series) -> pd.Series:
        mean = prices.rolling(self.window).mean()
        std = prices.rolling(self.window).std()
        z = ((prices - mean) / std).to_numpy()
        pos = np.zeros(len(prices))
        current = 0.0
        for t, zt in enumerate(z):
            if np.isnan(zt):
                current = 0.0
            elif current == 0.0:
                if zt < -self.entry:
                    current = 1.0
                elif zt > self.entry:
                    current = -1.0
            elif abs(zt) < self.exit:
                current = 0.0
            pos[t] = current
        return pd.Series(pos, index=prices.index)


@dataclass(repr=False)
class VolatilityTarget(Strategy):
    """Wraps another strategy and scales its position so that the portfolio aims
    at a constant volatility (smaller positions in stormy markets)."""

    base: Strategy
    target_vol: float = 0.10
    window: int = 63
    max_leverage: float = 2.0
    name = "Vol-targeted"

    def positions(self, prices: pd.Series) -> pd.Series:
        realized = prices.pct_change().rolling(self.window).std() * np.sqrt(252)
        scale = (self.target_vol / realized).clip(upper=self.max_leverage).fillna(0.0)
        return self.base.positions(prices) * scale
