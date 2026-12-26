from __future__ import annotations

import numpy as np
import pytest

from optengine import max_drawdown, run_backtest


def _returns(seed: int = 0, periods: int = 140, assets: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0005, 0.01, (periods, assets))


def test_max_drawdown_simple_curve() -> None:
    assert max_drawdown(np.array([1.0, 1.2, 0.9, 1.3, 1.1])) == pytest.approx(0.25)
    assert max_drawdown(np.array([1.0, 1.1, 1.2])) == 0.0


def test_backtest_shapes_feasibility_and_costs() -> None:
    returns = _returns()
    result = run_backtest(
        returns, lookback=40, rebalance_every=10, risk_aversion=1.0,
        cost_bps=5.0, lower=0.0, upper=0.6, backend="python",
    )
    assert result.equity_curve.shape == (returns.shape[0] - 40 + 1,)
    assert result.equity_curve[0] == 1.0
    assert np.all(result.equity_curve > 0)
    assert len(result.weights_history) == len(range(40, 140, 10))  # t = 40, 50, ..., 130
    for t, weights in result.weights_history:
        assert weights.shape == (4,)
        assert abs(float(weights.sum()) - 1.0) < 1e-8
        assert np.all(weights >= -1e-9) and np.all(weights <= 0.6 + 1e-9)
    assert np.allclose(result.costs, result.turnover * 5.0 / 1e4)
    metrics = result.metrics
    for key in ("total_return", "annualized_return", "annualized_volatility", "sharpe", "max_drawdown", "total_turnover", "total_cost"):
        assert key in metrics and np.isfinite(metrics[key])


def test_costs_reduce_performance_and_shrinkage_is_optional() -> None:
    returns = _returns(1)
    free = run_backtest(returns, lookback=40, rebalance_every=5, cost_bps=0.0, backend="python")
    costly = run_backtest(returns, lookback=40, rebalance_every=5, cost_bps=50.0, backend="python")
    assert costly.metrics["total_return"] < free.metrics["total_return"]
    shrunk = run_backtest(returns, lookback=40, rebalance_every=5, shrinkage=0.2, backend="python")
    assert shrunk.metrics["rebalances"] == free.metrics["rebalances"]


def test_backtest_validates_arguments() -> None:
    returns = _returns(periods=30)
    with pytest.raises(ValueError):
        run_backtest(returns, lookback=30)
    with pytest.raises(ValueError):
        run_backtest(returns, lookback=10, rebalance_every=0)
    with pytest.raises(ValueError):
        run_backtest(returns, lookback=10, cost_bps=-1)
