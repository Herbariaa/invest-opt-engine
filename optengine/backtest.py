"""Walk-forward mean-variance backtest with transaction costs.

Two implementations of the same recursion are provided:

* :func:`run_backtest` processes each holding block with NumPy: weight drift
  and portfolio returns are computed for all periods of the block at once from
  cumulative asset growth factors.
* :func:`run_backtest_reference` is the original period-by-period Python loop.
  It is kept as the regression oracle and as the "online" side of
  ``optengine.backtest_benchmark``.

For a block with target weights ``w`` and asset returns ``r_0..r_{m-1}`` the
buy-and-hold growth factors are ``G_{j,i} = prod_{k<j}(1 + r_{k,i})`` and the
portfolio wealth path is ``sum_i w_i G_{j,i}``; the period return is the ratio
of consecutive wealth values and the end-of-block weights are
``w_i G_{m,i} / sum_k w_k G_{m,k}``.  This is algebraically the same as
drifting ``w <- w * (1 + r) / sum(w * (1 + r))`` every period.
"""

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


def _validate_backtest_args(
    returns: np.ndarray, lookback: int, rebalance_every: int, cost_bps: float
) -> np.ndarray:
    returns = np.asarray(returns, dtype=np.float64)
    if returns.ndim != 2 or returns.shape[0] <= lookback or returns.shape[1] < 1:
        raise ValueError("returns must be 2-D with more rows than lookback")
    if lookback < 2 or rebalance_every < 1:
        raise ValueError("lookback must be >= 2 and rebalance_every >= 1")
    if cost_bps < 0:
        raise ValueError("cost_bps must be non-negative")
    if not np.all(np.isfinite(returns)):
        raise ValueError("returns contains NaN or infinite values")
    return returns


def _solve_target(
    window: np.ndarray,
    *,
    risk_aversion: float,
    shrinkage: float | None,
    annualization: float,
    lower: float,
    upper: float,
    backend: str,
    sector_exposure: np.ndarray | None,
    sector_upper: np.ndarray | float | None,
    turnover_limit: float | None,
    previous_weights: np.ndarray,
) -> np.ndarray:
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
        sector_exposure=sector_exposure,
        sector_upper=sector_upper,
        turnover_limit=turnover_limit,
        previous_weights=previous_weights if turnover_limit is not None else None,
        backend=backend,
    )
    return result.weights


def compound_block(
    weights: np.ndarray, block_returns: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized buy-and-hold block: period returns and end-of-block weights.

    ``weights`` are the target weights at the start of the block (sum to one),
    ``block_returns`` has shape ``(periods, assets)``.  Returns
    ``(period_returns, end_weights)`` where ``period_returns`` excludes costs.
    """
    weights = np.asarray(weights, dtype=np.float64)
    block_returns = np.asarray(block_returns, dtype=np.float64)
    growth = np.cumprod(1.0 + block_returns, axis=0)
    portfolio_growth = growth @ weights
    wealth = np.empty(portfolio_growth.shape[0] + 1, dtype=np.float64)
    wealth[0] = 1.0
    wealth[1:] = portfolio_growth
    period_returns = wealth[1:] / wealth[:-1] - 1.0
    total = float(portfolio_growth[-1])
    if total > 0.0:
        end_weights = weights * growth[-1] / total
    else:
        end_weights = weights.copy()
    return period_returns, end_weights


def _compound_block_sequential(
    weights: np.ndarray, block_returns: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Period-by-period reference recursion used for degenerate return paths."""
    weights = np.asarray(weights, dtype=np.float64).copy()
    out = np.empty(block_returns.shape[0], dtype=np.float64)
    for index in range(block_returns.shape[0]):
        asset_return = block_returns[index]
        out[index] = float(weights @ asset_return)
        grown = weights * (1.0 + asset_return)
        total = float(grown.sum())
        if total > 0.0:
            weights = grown / total
    return out, weights


def _block_period_returns(weights: np.ndarray, block_returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized path, falling back to the sequential recursion if any 1+r <= 0."""
    if np.any(1.0 + block_returns <= 0.0):
        # Beyond -100% asset returns the reference loop's "total > 0" guard makes
        # the algebraic shortcut unsafe; keep exact parity via the sequential path.
        return _compound_block_sequential(weights, block_returns)
    return compound_block(weights, block_returns)


def _backtest_metrics(
    curve: np.ndarray,
    period_returns_array: np.ndarray,
    turnover_list: list[float],
    cost_list: list[float],
    annualization: float,
) -> dict[str, float]:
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
    return {
        "total_return": float(curve[-1] - 1.0),
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown(curve),
        "rebalances": float(len(turnover_list)),
        "total_turnover": float(np.sum(turnover_list)),
        "total_cost": float(np.sum(cost_list)),
    }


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
    sector_exposure: np.ndarray | None = None,
    sector_upper: np.ndarray | float | None = None,
    turnover_limit: float | None = None,
) -> BacktestResult:
    """Rolling-window backtest: estimate, optimize, hold, rebalance.

    At each rebalance ``t`` only returns up to ``t - 1`` are used: mean and
    covariance are annualised, the QP is solved, and the target weights are
    held for ``rebalance_every`` periods with daily drift.  Turnover is charged
    at ``cost_bps`` basis points per unit of one-way traded weight.

    The holding period is processed as one vectorized block (see
    :func:`compound_block`); ``run_backtest_reference`` is the equivalent
    period-by-period loop.  ``sector_exposure``/``sector_upper`` and
    ``turnover_limit`` are passed to the optimizer at each rebalance, where the
    turnover limit applies to ``||target - current_drifted_weights||_1``.
    Constrained solves use OSQP, so ``backend="native"`` is rejected when either
    constraint is active.
    """
    returns = _validate_backtest_args(returns, lookback, rebalance_every, cost_bps)

    n_assets = returns.shape[1]
    n_periods = returns.shape[0]
    equity_values = [1.0]
    return_chunks: list[np.ndarray] = []
    weights_history: list[tuple[int, np.ndarray]] = []
    turnover_list: list[float] = []
    cost_list: list[float] = []
    weights = np.full(n_assets, 1.0 / n_assets)

    for t in range(lookback, n_periods, rebalance_every):
        window = returns[t - lookback : t]
        target = _solve_target(
            window,
            risk_aversion=risk_aversion,
            shrinkage=shrinkage,
            annualization=annualization,
            lower=lower,
            upper=upper,
            backend=backend,
            sector_exposure=sector_exposure,
            sector_upper=sector_upper,
            turnover_limit=turnover_limit,
            previous_weights=weights,
        )
        turnover = float(np.abs(target - weights).sum())
        cost = turnover * cost_bps / 1e4
        weights = target
        turnover_list.append(turnover)
        cost_list.append(cost)
        weights_history.append((t, weights.copy()))

        block = returns[t : min(t + rebalance_every, n_periods)]
        block_returns, weights = _block_period_returns(weights, block)
        block_returns = block_returns.copy()
        block_returns[0] -= cost
        # Equity path for the whole block in one cumulative product.
        path = equity_values[-1] * np.cumprod(1.0 + block_returns)
        equity_values.extend(path.tolist())
        return_chunks.append(block_returns)

    curve = np.asarray(equity_values, dtype=np.float64)
    period_returns_array = np.concatenate(return_chunks)
    metrics = _backtest_metrics(curve, period_returns_array, turnover_list, cost_list, annualization)
    return BacktestResult(
        equity_curve=curve,
        period_returns=period_returns_array,
        weights_history=weights_history,
        turnover=np.asarray(turnover_list),
        costs=np.asarray(cost_list),
        metrics=metrics,
    )


def run_backtest_reference(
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
    sector_exposure: np.ndarray | None = None,
    sector_upper: np.ndarray | float | None = None,
    turnover_limit: float | None = None,
) -> BacktestResult:
    """Original period-by-period implementation, kept as the regression oracle."""
    returns = _validate_backtest_args(returns, lookback, rebalance_every, cost_bps)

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
            target = _solve_target(
                window,
                risk_aversion=risk_aversion,
                shrinkage=shrinkage,
                annualization=annualization,
                lower=lower,
                upper=upper,
                backend=backend,
                sector_exposure=sector_exposure,
                sector_upper=sector_upper,
                turnover_limit=turnover_limit,
                previous_weights=weights,
            )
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
    metrics = _backtest_metrics(curve, period_returns_array, turnover_list, cost_list, annualization)
    return BacktestResult(
        equity_curve=curve,
        period_returns=period_returns_array,
        weights_history=weights_history,
        turnover=np.asarray(turnover_list),
        costs=np.asarray(cost_list),
        metrics=metrics,
    )
