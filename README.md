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
- **Data**: Yahoo Finance (`yfinance`), any CSV, or synthetic markets with or without a real edge
- **16 unit tests**, including a test that a "cheating" strategy can't profit from future data

## Results on the S&P 500 (SPY, 2005–2026)

### 1. Comparing strategies

Daily SPY prices from Yahoo Finance (dividends included), 5 bps per trade:

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| Buy & Hold | 10.5% | 18.9% | 0.62 | −55.2% |
| MA crossover 50/200 | 8.6% | 13.7% | 0.68 | −33.7% |
| Momentum 12-1 | 8.7% | 14.8% | 0.64 | −33.7% |
| Mean reversion | 3.4% | 13.4% | 0.32 | −35.2% |
| Momentum + vol target 10% | 6.2% | 10.0% | 0.65 | −17.1% |

![Equity curves](figures/equity_curves.png)

**What this shows:**

- **No strategy beats Buy & Hold on raw return.** Over two decades, simply holding the index earned the most.
- **Trend filters are a risk tool, not a return engine.** The moving-average and momentum rules stepped
  out of the market during the 2008 crash. That cut the worst loss from −55% to −34%, with a slightly
  better Sharpe ratio.
- **Volatility targeting cuts the worst loss to −17%** while keeping the same risk-adjusted return as Buy & Hold.
- **Mean reversion does not work on the index at a daily horizon.** It trades a lot and earns little.

### 2. Costs kill fast strategies

| Strategy | 0 bps | 5 bps | 20 bps | 50 bps |
|---|---|---|---|---|
| MA crossover 50/200 | 0.68 | 0.68 | 0.66 | 0.64 |
| MA crossover 5/20 | 0.54 | 0.47 | 0.28 | −0.11 |
| Mean reversion | 0.39 | 0.32 | 0.11 | −0.31 |

*Sharpe ratio by cost per trade.*

![Cost sensitivity](figures/cost_sensitivity.png)

The slow 50/200 crossover trades about once a year and barely notices costs.
The fast strategies lose their whole edge once trading costs are realistic.

### 3. Overfitting: in-sample vs out-of-sample (simulated markets)

![Overfitting](figures/overfitting.png)

To see overfitting clearly, the true edge has to be known in advance, so this test uses simulated markets.
For each of 50 of them, 16 parameter sets are tuned on 5 years of data, then traded on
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
python examples/demo.py --ticker SPY  # real S&P 500 data, regenerates the figures
python examples/demo.py               # same analysis on a synthetic market (offline)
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
