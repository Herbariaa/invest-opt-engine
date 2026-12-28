"""End-to-end demo: shrunk covariance → QP (Python vs C++) → frontier → constraints → backtest.

Run from the repository root:

    python examples/demo.py
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from optengine import (  # noqa: E402
    native_available,
    run_backtest,
    shrink_covariance,
    solve,
    trace_frontier,
)


def make_returns(seed: int = 2026, periods: int = 1000, assets: int = 8) -> np.ndarray:
    """Synthetic one-factor returns: common factor + asset-specific noise."""
    rng = np.random.default_rng(seed)
    factor = rng.normal(0.00035, 0.009, periods)
    loadings = rng.uniform(0.5, 1.5, assets)
    idiosyncratic = rng.normal(0.0, 0.007, (periods, assets))
    return 0.00015 + np.outer(factor, loadings) + idiosyncratic


def timed_solves(mu, cov, lower, upper, backend: str, repeat: int) -> float:
    for _ in range(5):  # warm-up
        solve(mu, cov, risk_aversion=2.0, lower=lower, upper=upper, backend=backend)
    samples = []
    for _ in range(repeat):
        started = time.perf_counter()
        solve(mu, cov, risk_aversion=2.0, lower=lower, upper=upper, backend=backend)
        samples.append((time.perf_counter() - started) * 1000.0)
    return statistics.median(samples)


def main() -> None:
    returns = make_returns()
    periods, assets = returns.shape
    mu = returns.mean(axis=0) * 252.0
    covariance, delta = shrink_covariance(returns)
    covariance *= 252.0
    lower = np.zeros(assets)
    upper = np.full(assets, 0.35)
    risk_aversion = 2.0

    print("=== 1. Data & covariance ===")
    print(f"returns: {periods} periods x {assets} assets (synthetic, seed=2026)")
    print(f"shrinkage delta (data-driven): {delta:.4f}")
    print("annualised expected returns:", np.round(mu, 4).tolist())
    print("annualised vols:            ", np.round(np.sqrt(np.diag(covariance)), 4).tolist())
    print(f"bounds: [{lower[0]:.2f}, {upper[0]:.2f}] per asset, risk_aversion={risk_aversion}")

    print("\n=== 2. Solver comparison (Python reference vs C++ core) ===")
    py = solve(mu, covariance, risk_aversion=risk_aversion, lower=lower, upper=upper, backend="python")
    print(
        f"python: iterations={py.iterations} converged={py.converged} "
        f"objective={py.objective:.8f} return={py.expected_return:.4f} "
        f"vol={py.volatility:.4f} sharpe={py.sharpe:.4f} kkt={py.kkt_residual:.2e}"
    )
    if native_available():
        native = solve(mu, covariance, risk_aversion=risk_aversion, lower=lower, upper=upper, backend="native")
        print(
            f"native: iterations={native.iterations} converged={native.converged} "
            f"objective={native.objective:.8f} return={native.expected_return:.4f} "
            f"vol={native.volatility:.4f} sharpe={native.sharpe:.4f} kkt={native.kkt_residual:.2e}"
        )
        print(f"max |w_python - w_native| = {float(np.max(np.abs(py.weights - native.weights))):.2e}")
        print("weights (native):", [round(float(x), 6) for x in native.weights])
        reps = 300
        py_med = timed_solves(mu, covariance, lower, upper, "python", reps)
        native_med = timed_solves(mu, covariance, lower, upper, "native", reps)
        print(f"median solve latency over {reps} calls: python={py_med:.3f} ms, native={native_med:.3f} ms, speedup={py_med / native_med:.2f}x")
    else:
        print("C++ core not built; run `make` first to enable the native comparison.")
        print("weights (python):", [round(float(x), 6) for x in py.weights])

    print("\n=== 3. Frontier trace (varying risk_aversion) ===")
    print(f"{'risk_aversion':>14} {'return':>9} {'vol':>9} {'sharpe':>8}")
    for point in trace_frontier(mu, covariance, n_points=7, lower=lower, upper=upper, backend="native" if native_available() else "python"):
        sharpe = f"{point.sharpe:.4f}" if point.sharpe is not None else "n/a"
        print(f"{point.risk_aversion:>14.4f} {point.expected_return:>9.4f} {point.volatility:>9.4f} {sharpe:>8}")

    print("\n=== 4. Walk-forward backtest ===")
    result = run_backtest(
        returns,
        lookback=120,
        rebalance_every=20,
        risk_aversion=2.0,
        shrinkage=delta,
        cost_bps=10.0,
        lower=0.0,
        upper=0.35,
        backend="native" if native_available() else "python",
    )
    for key, value in result.metrics.items():
        print(f"{key:>24}: {value:.6f}")

    print("\n=== 5. Sector exposure & turnover constraints (OSQP) ===")
    n_sectors = 4
    sector_exposure = np.zeros((n_sectors, assets))
    for asset in range(assets):
        sector_exposure[asset % n_sectors, asset] = 1.0
    sector_upper = np.array([0.30, 0.30, 0.25, 0.30])
    previous_weights = np.full(assets, 1.0 / assets)
    turnover_limit = 0.30
    print(f"sector caps: {sector_upper.tolist()}; previous weights: equal weight; turnover limit: {turnover_limit}")
    variants = {
        "none": {},
        "sector": {"sector_exposure": sector_exposure, "sector_upper": sector_upper},
        "turnover": {"turnover_limit": turnover_limit, "previous_weights": previous_weights},
        "both": {
            "sector_exposure": sector_exposure,
            "sector_upper": sector_upper,
            "turnover_limit": turnover_limit,
            "previous_weights": previous_weights,
        },
    }
    for name, constraints in variants.items():
        solution = solve(
            mu, covariance, risk_aversion=risk_aversion, lower=lower, upper=upper,
            backend="osqp", **constraints,
        )
        sector_weights = sector_exposure @ solution.weights
        turnover = float(np.abs(solution.weights - previous_weights).sum())
        binding = ", ".join(
            sector
            for sector, exposure in zip("ABCD", sector_weights)
            if exposure > sector_upper["ABCD".index(sector)] - 1e-6
        ) or "none"
        print(
            f"{name:>8}: objective={solution.objective:.8f} kkt={solution.kkt_residual:.2e} "
            f"iterations={solution.iterations} turnover={turnover:.4f} "
            f"binding sectors={binding}"
        )
        print("          weights:", [round(float(x), 4) for x in solution.weights])
        print("          sector exposures:", [round(float(x), 4) for x in sector_weights])

    constrained_backtest = run_backtest(
        returns,
        lookback=120,
        rebalance_every=20,
        risk_aversion=2.0,
        shrinkage=delta,
        cost_bps=10.0,
        lower=0.0,
        upper=0.35,
        backend="osqp",
        sector_exposure=sector_exposure,
        sector_upper=sector_upper,
        turnover_limit=turnover_limit,
    )
    max_sector = max(float(np.max(sector_exposure @ weights)) for _, weights in constrained_backtest.weights_history)
    print(
        f"constrained backtest: total_return={constrained_backtest.metrics['total_return']:.4f} "
        f"sharpe={constrained_backtest.metrics['sharpe']:.4f} "
        f"total_turnover={constrained_backtest.metrics['total_turnover']:.4f}"
    )
    print(
        f"max sector exposure over rebalances={max_sector:.4f} "
        f"(cap {float(sector_upper.max()):.2f}); "
        f"max turnover per rebalance={float(constrained_backtest.turnover.max()):.4f} (limit {turnover_limit:.2f})"
    )


if __name__ == "__main__":
    main()
