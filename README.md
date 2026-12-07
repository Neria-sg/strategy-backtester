# strategy-backtester — An Honest Backtesting Engine

A from-scratch Python engine to test systematic trading strategies on historical prices,
built around the three mistakes that make most backtests lie:

1. **Look-ahead bias**: using information you would not have had at the time
2. **Ignoring trading costs**: commissions, spreads and slippage
3. **Overfitting**: tuning parameters until the past looks perfect

## Features

- **Vectorised engine** (pandas): signals are always executed the *next* day, and every trade pays a cost in basis points
- **Strategies**: Buy & Hold, moving-average crossover, time-series momentum (12-1), Bollinger mean reversion, volatility targeting
- **Metrics**: CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, hit rate, exposure, turnover
- **Validation**: parameter grid search and **walk-forward** out-of-sample testing
- **Data**: any CSV, Yahoo Finance (`yfinance`), or synthetic markets with or without a real edge
- **16 unit tests**, including a test that a "cheating" strategy can't profit from future data

## Results

### 1. Comparing strategies

Synthetic market, 15 years, 5 bps per trade:

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| Buy & Hold | 9.8% | 18.1% | 0.61 | −57.7% |
| MA crossover 50/200 | 10.7% | 13.1% | 0.84 | −52.2% |
| Momentum 12-1 | 12.9% | 13.3% | 0.97 | −32.4% |
| Mean reversion | −13.7% | 12.3% | −1.14 | −89.6% |
| Momentum + vol target 10% | 7.5% | 7.6% | 0.98 | −20.1% |

![Equity curves](figures/equity_curves.png)

This market was generated with multi-month trends, so trend following works and mean reversion
loses. Volatility targeting keeps about the same Sharpe ratio and cuts the worst loss from −32% to −20%.

### 2. Costs kill fast strategies

![Cost sensitivity](figures/cost_sensitivity.png)

A slow 50/200 crossover trades about twice a year and barely notices costs.
A fast 5/20 crossover loses most of its Sharpe ratio at 50 bps per trade.

### 3. Overfitting: in-sample vs out-of-sample

![Overfitting](figures/overfitting.png)

For each of 50 simulated markets, 16 parameter sets are tuned on 5 years of data, then traded on
the next, unseen year, rolling forward over 20 years (walk-forward).

- On a **random walk**, the best parameters show a Sharpe of about 0.5 in-sample, and that
  advantage disappears out of sample (about 0.07). It was pure luck.
- On a **trending market**, a real edge survives out of sample (about 0.8), though it is
  smaller than the in-sample number suggested.

The in-sample number is always optimistic. Only the out-of-sample number counts.

## Quick start

```bash
git clone https://github.com/Neria-sg/strategy-backtester.git
cd strategy-backtester
pip install -e ".[dev,data]"

pytest                              # 16 tests
python examples/demo.py             # synthetic markets, regenerates the figures
python examples/demo.py --ticker SPY  # same analysis on real S&P 500 data
```

```python
from backtester import load_yahoo, run_backtest, Momentum

prices = load_yahoo("SPY", start="2005-01-01")
result = run_backtest(prices, Momentum(lookback=252, skip=21), cost_bps=5)
print(result)          # CAGR, Sharpe, max drawdown...
result.equity.plot()   # growth of $1
```

### Writing your own strategy

```python
from backtester import Strategy

class MyStrategy(Strategy):
    name = "My strategy"

    def positions(self, prices):
        # return +1 (long), 0 (flat) or -1 (short) for each day,
        # using only data up to that day: the engine trades it the next day
        return (prices > prices.rolling(100).mean()).astype(float)
```

## Project structure

```
src/backtester/
    data.py          CSV, Yahoo Finance and synthetic price series
    strategies.py    strategy classes
    engine.py        backtest engine (next-day execution, transaction costs)
    metrics.py       performance and risk metrics
    validation.py    grid search and walk-forward analysis
tests/               unit tests
examples/demo.py     full analysis and figures
```

## Roadmap

- [ ] Multi-asset portfolios (cross-sectional momentum, risk parity)
- [ ] Short-borrow costs and leverage financing
- [ ] Bootstrap confidence intervals for the Sharpe ratio
- [ ] Machine-learning signals with purged cross-validation

## Author

**Neria Saghroun**, Computer Science student, Lev Academic Center (JCT), Jerusalem
