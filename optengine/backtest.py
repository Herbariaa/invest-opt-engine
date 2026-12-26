"""Walk-forward mean-variance backtest with transaction costs."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .covariance import sample_covariance, shrink_covariance
from .optimizer import OptimizationResult, solve


@dataclass(slots=True)
class BacktestResult:
    equity_curve: np.ndarray
    period_returns: np.ndarray
    weights_history: list[tuple[int, np.ndarray]] = field(default_factory=list)
    turnover: np.ndarray = field(default_factory=lambda: np.zeros(0))
    costs: np.ndarray = field(default_factory=lambda: np.zeros(0))
    metrics: dict[str, float] = field(default_factory=dict)


def max_drawdown(equity: np.ndarray) -> float:
    """Maximum peak-to-trough decline of an equity curve, as a positive number."""
    curve = np.asarray(equity, dtype=np.float64)
    if curve.size == 0:
        return 0.0
    peaks = np.maximum.accumulate(curve)
    drawdowns = 1.0 - curve / peaks
    return float(np.max(drawdowns))


def run_backtest(
    returns: np.ndarray,
    *,
    lookback: int = 60,
    rebalance_every: int = 20,
    risk_aversion: float = 2.0,
    shrinkage: float | None = None,
    cost_bps: float = 10.0,
    lower: float = 0.0,
    upper: float = 1.0,
    annualization: float = 252.0,
    backend: str = "auto",
) -> BacktestResult:
    """Rolling-window backtest: estimate, optimize, hold, rebalance.

    At each rebalance ``t`` only returns up to ``t - 1`` are used: mean and
    covariance are annualised, the QP is solved, and the target weights are
    held for ``rebalance_every`` periods with daily drift.  Turnover is charged
    at ``cost_bps`` basis points per unit of one-way traded weight.
    """
    returns = np.asarray(returns, dtype=np.float64)
    if returns.ndim != 2 or returns.shape[0] <= lookback or returns.shape[1] < 1:
        raise ValueError("returns must be 2-D with more rows than lookback")
    if lookback < 2 or rebalance_every < 1:
        raise ValueError("lookback must be >= 2 and rebalance_every >= 1")
    if cost_bps < 0:
        raise ValueError("cost_bps must be non-negative")
    if not np.all(np.isfinite(returns)):
        raise ValueError("returns contains NaN or infinite values")

    n_assets = returns.shape[1]
    n_periods = returns.shape[0]
    equity = 1.0
    equity_curve = [equity]
    period_returns: list[float] = []
    weights_history: list[tuple[int, np.ndarray]] = []
    turnover_list: list[float] = []
    cost_list: list[float] = []
    weights = np.full(n_assets, 1.0 / n_assets)

    for t in range(lookback, n_periods):
        cost = 0.0
        if (t - lookback) % rebalance_every == 0:
            window = returns[t - lookback : t]
            mean = window.mean(axis=0) * annualization
            if shrinkage is None:
                covariance = sample_covariance(window) * annualization
            else:
                covariance, _ = shrink_covariance(window, delta=float(shrinkage))
                covariance = covariance * annualization
            result: OptimizationResult = solve(
                mean,
                covariance,
                risk_aversion=risk_aversion,
                lower=lower,
                upper=upper,
                backend=backend,
            )
            target = result.weights
            turnover = float(np.abs(target - weights).sum())
            cost = turnover * cost_bps / 1e4
            weights = target
            turnover_list.append(turnover)
            cost_list.append(cost)
            weights_history.append((t, weights.copy()))

        period_return = float(weights @ returns[t]) - cost
        equity *= 1.0 + period_return
        equity_curve.append(equity)
        period_returns.append(period_return)

        # Weights drift with asset returns until the next rebalance.
        grown = weights * (1.0 + returns[t])
        total = grown.sum()
        if total > 0:
            weights = grown / total

    curve = np.asarray(equity_curve)
    period_returns_array = np.asarray(period_returns)
    periods = len(period_returns_array)
    annualized_return = (
        float(curve[-1] ** (annualization / periods) - 1.0) if periods > 0 else 0.0
    )
    annualized_volatility = (
        float(np.std(period_returns_array, ddof=1) * np.sqrt(annualization))
        if periods > 1
        else 0.0
    )
    sharpe = (
        annualized_return / annualized_volatility
        if annualized_volatility > 1e-12
        else 0.0
    )
    metrics = {
        "total_return": float(curve[-1] - 1.0),
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown(curve),
        "rebalances": float(len(turnover_list)),
        "total_turnover": float(np.sum(turnover_list)),
        "total_cost": float(np.sum(cost_list)),
    }
    return BacktestResult(
        equity_curve=curve,
        period_returns=period_returns_array,
        weights_history=weights_history,
        turnover=np.asarray(turnover_list),
        costs=np.asarray(cost_list),
        metrics=metrics,
    )
