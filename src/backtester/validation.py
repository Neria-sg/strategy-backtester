"""Out-of-sample validation: the difference between a real edge and a lucky fit.

If you try 100 parameter combinations on the same data, the best one will look
great just by chance. The only honest test is on data the optimisation never saw.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from .engine import run_backtest
from .metrics import sharpe_ratio
from .strategies import Strategy


def grid_search(
    prices: pd.Series,
    make_strategy: Callable[..., Strategy],
    param_grid: dict[str, list],
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Sharpe ratio of every parameter combination. Invalid combinations are skipped."""
    rows = []
    keys = list(param_grid)
    for values in itertools.product(*param_grid.values()):
        params = dict(zip(keys, values))
        try:
            strat = make_strategy(**params)
        except ValueError:
            continue
        result = run_backtest(prices, strat, cost_bps)
        rows.append({**params, "sharpe": result.stats["Sharpe"]})
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False, ignore_index=True)


@dataclass
class WalkForwardResult:
    returns: pd.Series  # stitched out-of-sample returns
    chosen_params: pd.DataFrame  # parameters picked at each step
    in_sample_sharpe: float  # average Sharpe of the chosen parameters on their training data
    out_of_sample_sharpe: float


def walk_forward(
    prices: pd.Series,
    make_strategy: Callable[..., Strategy],
    param_grid: dict[str, list],
    train_days: int = 252 * 5,
    test_days: int = 252,
    cost_bps: float = 5.0,
) -> WalkForwardResult:
    """Repeatedly: optimise on `train_days`, then trade the next `test_days` with the winner.

    Each test window is backtested with the full history up to its end, so
    indicators like a 200-day average are already warmed up, but only the
    test-window returns are kept.
    """
    oos_chunks, choices, is_sharpes = [], [], []
    start = 0
    while start + train_days + test_days <= len(prices):
        train = prices.iloc[start : start + train_days]
        test_end = start + train_days + test_days
        table = grid_search(train, make_strategy, param_grid, cost_bps)
        best = table.iloc[0]
        params = {k: (int(best[k]) if isinstance(param_grid[k][0], int) else best[k]) for k in param_grid}

        full = run_backtest(prices.iloc[:test_end], make_strategy(**params), cost_bps)
        test_index = prices.index[start + train_days : test_end]
        oos_chunks.append(full.returns.loc[test_index])
        choices.append({"test_start": prices.index[start + train_days].date(), **params})
        is_sharpes.append(best["sharpe"])
        start += test_days

    if not oos_chunks:
        raise ValueError("not enough data for one train + test window")
    oos = pd.concat(oos_chunks)
    return WalkForwardResult(
        returns=oos,
        chosen_params=pd.DataFrame(choices),
        in_sample_sharpe=float(pd.Series(is_sharpes).mean()),
        out_of_sample_sharpe=sharpe_ratio(oos),
    )
