"""Performance metrics computed from daily strategy returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def equity_curve(returns: pd.Series, start: float = 1.0) -> pd.Series:
    return start * (1 + returns).cumprod()


def cagr(returns: pd.Series) -> float:
    """Compound annual growth rate."""
    if len(returns) == 0:
        return 0.0
    total = float((1 + returns).prod())
    years = len(returns) / TRADING_DAYS
    return total ** (1 / years) - 1 if total > 0 else -1.0


def annual_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    """Annualised Sharpe ratio: average excess return per unit of risk."""
    excess = returns - risk_free / TRADING_DAYS
    std = excess.std(ddof=1)
    return 0.0 if std == 0 or np.isnan(std) else float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def sortino_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    """Like Sharpe, but only penalises downside volatility."""
    excess = returns - risk_free / TRADING_DAYS
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    return 0.0 if downside == 0 else float(excess.mean() / downside * np.sqrt(TRADING_DAYS))


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Percentage loss from the previous peak, at every date (0 or negative)."""
    equity = equity_curve(returns)
    peak = np.maximum(equity.cummax(), 1.0)  # the starting capital counts as a peak
    return equity / peak - 1


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown_series(returns).min()) if len(returns) else 0.0


def calmar_ratio(returns: pd.Series) -> float:
    mdd = max_drawdown(returns)
    return 0.0 if mdd == 0 else cagr(returns) / abs(mdd)


def summary(returns: pd.Series, positions: pd.Series | None = None) -> dict[str, float]:
    stats = {
        "CAGR": cagr(returns),
        "Volatility": annual_volatility(returns),
        "Sharpe": sharpe_ratio(returns),
        "Sortino": sortino_ratio(returns),
        "Max drawdown": max_drawdown(returns),
        "Calmar": calmar_ratio(returns),
        "Hit rate": float((returns[returns != 0] > 0).mean()) if (returns != 0).any() else 0.0,
    }
    if positions is not None:
        stats["Exposure"] = float((positions != 0).mean())
        stats["Turnover/yr"] = float(positions.diff().abs().sum() / (len(positions) / TRADING_DAYS))
    return stats
