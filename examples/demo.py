"""End-to-end demo on synthetic data (runs offline) that produces the README figures.

    python examples/demo.py                 # synthetic markets
    python examples/demo.py --ticker SPY    # real data, needs `pip install yfinance`
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from backtester import (
    BuyAndHold,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    VolatilityTarget,
    compare,
    load_yahoo,
    run_backtest,
    synthetic_prices,
    walk_forward,
)

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)
PCT_COLS = ["CAGR", "Volatility", "Max drawdown", "Hit rate", "Exposure"]


def show(table: pd.DataFrame) -> None:
    out = table.copy()
    for col in out.columns:
        out[col] = out[col].map(lambda v, c=col: f"{v:.1%}" if c in PCT_COLS else f"{v:.2f}")
    print(out.to_string())


def strategy_comparison(prices: pd.Series, label: str) -> None:
    print(f"\n=== Strategy comparison ({label}, 5 bps costs) ===")
    strategies = [
        BuyAndHold(),
        MovingAverageCrossover(50, 200),
        Momentum(252, 21),
        MeanReversion(20, 2.0, 0.5),
        VolatilityTarget(Momentum(252, 21), target_vol=0.10),
    ]
    show(compare(prices, strategies))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for strat in strategies:
        res = run_backtest(prices, strat)
        ax1.plot(res.equity, label=res.strategy, lw=1.2)
        ax2.plot(res.drawdown, lw=1.0)
    ax1.set_yscale("log")
    ax1.set_ylabel("Growth of $1 (log)")
    ax1.set_title(f"Strategies on {label}")
    ax1.legend(fontsize=8)
    ax2.set_ylabel("Drawdown")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "equity_curves.png", dpi=130)
    plt.close(fig)


def cost_sensitivity(prices: pd.Series) -> None:
    print("\n=== Sharpe vs transaction costs ===")
    costs = [0, 2, 5, 10, 20, 50]
    strategies = {"MA crossover 50/200": MovingAverageCrossover(50, 200), "MA crossover 5/20": MovingAverageCrossover(5, 20), "Mean reversion": MeanReversion()}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for name, strat in strategies.items():
        sharpes = [run_backtest(prices, strat, c).stats["Sharpe"] for c in costs]
        print(f"{name:<22}" + "  ".join(f"{c:>3}bps: {s:+.2f}" for c, s in zip(costs, sharpes)))
        ax.plot(costs, sharpes, marker="o", label=name)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Cost per trade (basis points)")
    ax.set_ylabel("Sharpe ratio")
    ax.set_title("Fast strategies die from trading costs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cost_sensitivity.png", dpi=130)
    plt.close(fig)


def overfitting_demo(n_markets: int = 50) -> None:
    print(f"\n=== Overfitting: in-sample vs out-of-sample Sharpe (walk-forward, average of {n_markets} markets) ===")
    grid = {"fast": [5, 10, 20, 40], "slow": [50, 100, 150, 200]}
    make = lambda fast, slow: MovingAverageCrossover(fast, slow, allow_short=True)  # noqa: E731
    kinds = {"Random walk\n(no edge)": 0.0, "Trending market\n(real edge)": 0.3}
    in_s, out_s = [], []
    for name, strength in kinds.items():
        runs = [
            walk_forward(
                synthetic_prices(252 * 20, annual_drift=0.0, trend_strength=strength, seed=seed),
                make, grid, train_days=252 * 5, test_days=252,
            )
            for seed in range(n_markets)
        ]
        in_s.append(sum(r.in_sample_sharpe for r in runs) / n_markets)
        out_s.append(sum(r.out_of_sample_sharpe for r in runs) / n_markets)
        print(f"{name.splitlines()[0]:<16} in-sample {in_s[-1]:+.2f}   out-of-sample {out_s[-1]:+.2f}")

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = range(len(kinds))
    ax.bar([i - 0.18 for i in x], in_s, width=0.36, label="Best in-sample")
    ax.bar([i + 0.18 for i in x], out_s, width=0.36, label="Out-of-sample")
    ax.set_xticks(list(x), list(kinds))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Average Sharpe ratio")
    ax.set_title("The best backtest always looks good. Only out-of-sample counts.", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "overfitting.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", help="run on real Yahoo Finance data instead of synthetic prices")
    args = parser.parse_args()

    if args.ticker:
        px, label = load_yahoo(args.ticker), args.ticker
    else:
        px, label = synthetic_prices(252 * 15, annual_drift=0.06, trend_strength=0.25, seed=2), "a synthetic market"

    strategy_comparison(px, label)
    cost_sensitivity(px)
    overfitting_demo()
    print(f"\nFigures saved in {FIG_DIR}")
