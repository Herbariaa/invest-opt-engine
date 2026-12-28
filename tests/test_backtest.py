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


# ---------------------------------------------------------------------------
# Issue #3: vectorized walk-forward vs the period-by-period reference loop
# ---------------------------------------------------------------------------
from optengine import compound_block, run_backtest_reference  # noqa: E402
from optengine.backtest import _compound_block_sequential  # noqa: E402
from optengine.backtest_benchmark import (  # noqa: E402
    benchmark_drift_kernel,
    generate_returns,
)


@pytest.mark.parametrize(
    "periods,assets,lookback,rebalance_every,seed",
    [
        (140, 4, 40, 10, 0),   # several full blocks
        (137, 5, 30, 1, 1),    # rebalance every day
        (150, 6, 60, 20, 2),   # partial final block
        (120, 3, 25, 7, 3),    # non-dividing block size
    ],
)
def test_vectorized_backtest_matches_reference(periods, assets, lookback, rebalance_every, seed) -> None:
    drift = 0.0004 if seed % 2 == 0 else -0.0004
    returns = drift + np.random.default_rng(seed).normal(0.0, 0.013, (periods, assets))
    options = dict(
        lookback=lookback, rebalance_every=rebalance_every, risk_aversion=1.0,
        cost_bps=8.0, lower=0.0, upper=0.5, backend="python",
    )
    batch = run_backtest(returns, **options)
    reference = run_backtest_reference(returns, **options)
    assert batch.equity_curve.shape == reference.equity_curve.shape == (periods - lookback + 1,)
    assert np.allclose(batch.equity_curve, reference.equity_curve, rtol=1e-12, atol=1e-13)
    assert np.allclose(batch.period_returns, reference.period_returns, rtol=1e-12, atol=1e-13)
    assert np.allclose(batch.turnover, reference.turnover, rtol=1e-9, atol=1e-12)
    for (t_a, w_a), (t_b, w_b) in zip(batch.weights_history, reference.weights_history):
        assert t_a == t_b and np.allclose(w_a, w_b, atol=1e-12)
    for key, value in batch.metrics.items():
        assert value == pytest.approx(reference.metrics[key], rel=1e-9, abs=1e-12)


def test_vectorized_backtest_matches_reference_with_shrinkage() -> None:
    returns = generate_returns(180, 6, seed=11)
    options = dict(
        lookback=50, rebalance_every=15, risk_aversion=2.0, shrinkage=0.2,
        cost_bps=5.0, lower=0.0, upper=0.4, backend="python",
    )
    batch = run_backtest(returns, **options)
    reference = run_backtest_reference(returns, **options)
    assert np.allclose(batch.equity_curve, reference.equity_curve, rtol=1e-12, atol=1e-13)


def test_vectorized_backtest_constrained_matches_reference_and_respects_limits() -> None:
    returns = generate_returns(240, 10, seed=5)
    n = returns.shape[1]
    sectors = 5
    exposure = np.zeros((sectors, n))
    for asset in range(n):
        exposure[asset % sectors, asset] = 1.0
    sector_upper = np.full(sectors, 0.32)
    limit = 0.35
    options = dict(
        lookback=60, rebalance_every=20, risk_aversion=2.0, cost_bps=10.0,
        lower=0.0, upper=0.2, backend="osqp",
        sector_exposure=exposure, sector_upper=sector_upper, turnover_limit=limit,
    )
    batch = run_backtest(returns, **options)
    reference = run_backtest_reference(returns, **options)
    assert np.allclose(batch.equity_curve, reference.equity_curve, rtol=1e-9, atol=1e-10)
    assert np.allclose(batch.period_returns, reference.period_returns, rtol=1e-9, atol=1e-11)
    assert len(batch.weights_history) == len(range(60, 240, 20))
    assert np.all(batch.turnover <= limit + 1e-6)
    for _, weights in batch.weights_history:
        assert abs(float(weights.sum()) - 1.0) < 1e-8
        assert np.all(weights >= -1e-8) and np.all(weights <= 0.2 + 1e-8)
        assert np.all(exposure @ weights <= sector_upper + 1e-7)


def test_vectorized_backtest_fallback_on_degenerate_returns() -> None:
    # An asset losing 100% in a single day makes 1 + r == 0; the vectorized path
    # must fall back to the sequential recursion and still match the reference.
    returns = generate_returns(100, 4, seed=9)
    returns[55, 1] = -1.0
    returns[80, 2] = -1.2  # below -100%: wealth factor negative
    options = dict(lookback=30, rebalance_every=10, risk_aversion=1.0, backend="python")
    batch = run_backtest(returns, **options)
    reference = run_backtest_reference(returns, **options)
    assert np.allclose(batch.equity_curve, reference.equity_curve, rtol=1e-12, atol=1e-13)
    assert np.allclose(batch.period_returns, reference.period_returns, rtol=1e-12, atol=1e-13)


def test_compound_block_closed_form_and_sequential_equivalence() -> None:
    weights = np.array([0.6, 0.4])
    block = np.array([[0.10, -0.05], [0.02, 0.04], [-0.01, 0.03]])
    period_returns, end_weights = compound_block(weights, block)
    # day 1: 0.6*0.10 + 0.4*(-0.05) = 0.04
    # drift: [0.6*1.10, 0.4*0.95] = [0.66, 0.38], normalised by 1.04
    expected_w1 = np.array([0.66, 0.38]) / 1.04
    # day 2: expected_w1 @ [0.02, 0.04]
    expected_r2 = float(expected_w1 @ block[1])
    seq_returns, seq_weights = _compound_block_sequential(weights, block)
    assert np.allclose(period_returns, seq_returns, atol=1e-15)
    assert np.allclose(end_weights, seq_weights, atol=1e-15)
    assert period_returns[0] == pytest.approx(0.04)
    assert period_returns[1] == pytest.approx(expected_r2)
    assert end_weights.sum() == pytest.approx(1.0)


def test_drift_kernel_benchmark_reports_parity() -> None:
    kernel = benchmark_drift_kernel(
        {"blocks": 30, "block_size": 5, "assets": 4, "repeats": 1, "seed": 7}
    )
    assert kernel["sequential_ms"] > 0 and kernel["vectorized_ms"] > 0
    assert kernel["speedup"] > 0
    assert kernel["max_abs_period_return_diff"] < 1e-12
    assert kernel["max_abs_end_weight_diff"] < 1e-12
