import numpy as np
import pandas as pd
import pytest

from backtester import (
    BuyAndHold,
    MeanReversion,
    Momentum,
    MovingAverageCrossover,
    Strategy,
    VolatilityTarget,
    compare,
    metrics,
    run_backtest,
    synthetic_prices,
    walk_forward,
)


@pytest.fixture
def prices():
    return synthetic_prices(n_days=252 * 4, seed=0)


class Clairvoyant(Strategy):
    """Cheats by looking at tomorrow's return. The engine must not let it profit."""

    name = "cheater"

    def positions(self, prices):
        tomorrow = prices.pct_change().shift(-1)
        return np.sign(tomorrow).fillna(0.0)


class TodayPeeker(Strategy):
    """Uses today's return to decide today's position (legal only if applied tomorrow)."""

    name = "peeker"

    def positions(self, prices):
        return np.sign(prices.pct_change()).fillna(0.0)


# ---------- engine ----------

def test_buy_and_hold_matches_price_return(prices):
    result = run_backtest(prices, BuyAndHold(), cost_bps=0)
    assert result.equity.iloc[-1] == pytest.approx(prices.iloc[-1] / prices.iloc[0], rel=1e-9)


def test_no_look_ahead_on_random_walk():
    # On a random walk, using today's information can't predict tomorrow's move.
    # Without the one-day shift, this strategy would show a huge fake Sharpe.
    rw = synthetic_prices(n_days=252 * 20, annual_drift=0.0, seed=1)
    result = run_backtest(rw, TodayPeeker(), cost_bps=0)
    assert abs(result.stats["Sharpe"]) < 0.6


def test_signal_is_applied_one_day_later(prices):
    target = Clairvoyant().positions(prices)
    result = run_backtest(prices, Clairvoyant(), cost_bps=0)
    pd.testing.assert_series_equal(result.positions, target.shift(1).iloc[1:], check_names=False)


def test_costs_reduce_returns(prices):
    strat = MovingAverageCrossover(10, 30)
    free = run_backtest(prices, strat, cost_bps=0)
    paid = run_backtest(prices, strat, cost_bps=20)
    assert paid.equity.iloc[-1] < free.equity.iloc[-1]
    n_trades_units = paid.positions.diff().abs().sum() + abs(paid.positions.iloc[0])
    assert paid.costs.sum() == pytest.approx(n_trades_units * 20 / 10_000)


def test_compare_returns_one_row_per_strategy(prices):
    table = compare(prices, [BuyAndHold(), Momentum(), MeanReversion()])
    assert list(table.index) == ["Buy & Hold", "Momentum", "Mean reversion"]
    assert {"Sharpe", "Max drawdown", "Turnover/yr"} <= set(table.columns)


# ---------- strategies ----------

def test_ma_crossover_warmup_and_values(prices):
    pos = MovingAverageCrossover(5, 20).positions(prices)
    assert (pos.iloc[:19] == 0).all()
    assert set(pos.unique()) <= {0.0, 1.0}
    assert set(MovingAverageCrossover(5, 20, allow_short=True).positions(prices).iloc[19:].unique()) <= {-1.0, 1.0}


def test_ma_crossover_rejects_bad_params():
    with pytest.raises(ValueError):
        MovingAverageCrossover(fast=50, slow=20)


def test_momentum_long_in_uptrend():
    up = pd.Series(np.linspace(100, 200, 400), index=pd.bdate_range("2020-01-01", periods=400))
    pos = Momentum(lookback=100, skip=10).positions(up)
    assert (pos.iloc[100:] == 1).all()


def test_mean_reversion_buys_the_dip():
    idx = pd.bdate_range("2020-01-01", periods=60)
    values = np.full(60, 100.0) + np.tile([0.5, -0.5], 30)
    values[40] = 90.0  # sudden crash
    pos = MeanReversion(window=20, entry=2.0, exit=0.5).positions(pd.Series(values, index=idx))
    assert pos.iloc[40] == 1.0


def test_vol_target_shrinks_positions_in_volatile_markets():
    calm = synthetic_prices(n_days=500, annual_vol=0.10, seed=2)
    wild = synthetic_prices(n_days=500, annual_vol=0.40, seed=2)
    strat = VolatilityTarget(BuyAndHold(), target_vol=0.10)
    assert strat.positions(wild).iloc[100:].mean() < strat.positions(calm).iloc[100:].mean()


# ---------- metrics ----------

def test_max_drawdown_known_value():
    r = pd.Series([0.10, -0.50, 0.20])  # 1 -> 1.1 -> 0.55 -> 0.66
    assert metrics.max_drawdown(r) == pytest.approx(-0.5)


def test_drawdown_counts_initial_capital():
    assert metrics.max_drawdown(pd.Series([-0.2, 0.1])) == pytest.approx(-0.2)


def test_cagr_known_value():
    daily = 1.10 ** (1 / 252) - 1
    assert metrics.cagr(pd.Series([daily] * 252 * 3)) == pytest.approx(0.10)


def test_sharpe_scales_with_sqrt_time():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0005, 0.01, 10_000))
    assert metrics.sharpe_ratio(r) == pytest.approx(r.mean() / r.std() * np.sqrt(252))
    assert metrics.sharpe_ratio(pd.Series([0.0] * 10)) == 0.0


# ---------- validation ----------

def test_trend_following_finds_real_edge():
    trending = synthetic_prices(n_days=252 * 12, annual_drift=0.0, trend_strength=0.4, seed=3)
    wf = walk_forward(
        trending,
        lambda lookback: Momentum(lookback=lookback, skip=0, allow_short=True),
        {"lookback": [60, 120, 250]},
        train_days=252 * 3,
        test_days=252,
        cost_bps=1,
    )
    assert wf.out_of_sample_sharpe > 0.5
    assert len(wf.returns) == 252 * 9
    assert wf.returns.index.is_unique


def test_overfitting_shows_up_out_of_sample():
    noise = synthetic_prices(n_days=252 * 12, annual_drift=0.0, seed=4)
    wf = walk_forward(
        noise,
        lambda fast, slow: MovingAverageCrossover(fast, slow, allow_short=True),
        {"fast": [5, 10, 20, 40], "slow": [50, 100, 150, 200]},
        train_days=252 * 3,
        test_days=252,
    )
    # the best in-sample combination always looks good; out of sample the edge disappears
    assert wf.in_sample_sharpe > wf.out_of_sample_sharpe
