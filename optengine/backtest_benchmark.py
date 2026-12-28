"""Benchmark the vectorized walk-forward backtest against the sequential loop.

Run with::

    python -m optengine.backtest_benchmark --out results/backtest_benchmark.json

Two layers are measured on the same synthetic data:

* ``drift_kernel``: only the hold-and-drift step (weight drift plus portfolio
  period returns), vectorized :func:`~optengine.backtest.compound_block` versus
  the day-by-day recursion, over many blocks.
* ``backtest``: the full walk-forward loop.  ``online_reference`` is
  :func:`~optengine.backtest.run_backtest_reference` (one Python iteration per
  day, as before this change); ``batch_vectorized`` is
  :func:`~optengine.backtest.run_backtest` (one NumPy pass per holding block).
  Both call the same optimizer at the same rebalance dates, so they spend the
  same time in the solver; the difference isolates the Python-level loop.

Every timing is a median over repeated runs.  The NAV curves and period
returns of the two paths are compared on every run and the maximum absolute
difference is recorded; the benchmark fails loudly if they disagree beyond
``1e-9``.  All data is synthetic; results depend on the machine and library
versions recorded in ``meta``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .backtest import (
    BacktestResult,
    _compound_block_sequential,
    compound_block,
    run_backtest,
    run_backtest_reference,
)
from .native import native_available


@dataclass
class BacktestCase:
    name: str
    periods: int
    assets: int
    lookback: int
    rebalance_every: int
    backend: str
    repeats: int
    constrained: bool = False


DEFAULT_CASES: tuple[BacktestCase, ...] = (
    BacktestCase("small_python", 1260, 8, 120, 20, "python", 3),
    BacktestCase("wide_python", 1500, 40, 120, 20, "python", 3),
    BacktestCase("small_native", 2000, 8, 120, 20, "native", 3),
    BacktestCase("long_native", 4000, 20, 250, 20, "native", 3),
    BacktestCase("annual_rebalance_native", 6000, 40, 250, 250, "native", 3),
    BacktestCase("buy_and_hold_native", 8000, 40, 250, 10000, "native", 3),
    BacktestCase("quarterly_constrained_osqp", 1500, 10, 120, 60, "osqp", 2, constrained=True),
)

KERNEL_CASE = {"blocks": 4000, "block_size": 20, "assets": 50, "repeats": 5, "seed": 7}


def generate_returns(periods: int, assets: int, seed: int) -> np.ndarray:
    """Synthetic daily returns: market factor, asset-specific drift and noise."""
    rng = np.random.default_rng(seed)
    market = rng.normal(0.00035, 0.008, (periods, 1))
    betas = rng.uniform(0.6, 1.4, (1, assets))
    drift = rng.normal(0.0002, 0.0003, (1, assets))
    idiosyncratic = rng.normal(0.0, 0.010, (periods, assets))
    return drift + betas * market + idiosyncratic


def _case_options(case: BacktestCase) -> dict[str, Any]:
    n = case.assets
    if not case.constrained:
        return dict(lower=0.0, upper=max(0.35, 1.25 / n))
    n_sectors = max(2, n // 2)
    exposure = np.zeros((n_sectors, n))
    for asset in range(n):
        exposure[asset % n_sectors, asset] = 1.0
    return dict(
        lower=0.0,
        upper=min(0.4, 2.0 / n),
        sector_exposure=exposure,
        sector_upper=float(1.6 / n_sectors),
        turnover_limit=0.35,
    )


def _parity(batch: BacktestResult, reference: BacktestResult) -> dict[str, float]:
    equity_diff = float(np.max(np.abs(batch.equity_curve - reference.equity_curve)))
    returns_diff = float(np.max(np.abs(batch.period_returns - reference.period_returns)))
    if equity_diff > 1e-9 or returns_diff > 1e-9:
        raise RuntimeError(
            f"vectorized backtest disagrees with reference: equity {equity_diff}, returns {returns_diff}"
        )
    return {
        "max_abs_equity_diff": equity_diff,
        "max_abs_period_return_diff": returns_diff,
        "total_return": float(batch.metrics["total_return"]),
        "total_turnover": float(batch.metrics["total_turnover"]),
        "rebalances": int(batch.metrics["rebalances"]),
    }


def _time_call(call: Callable[[], BacktestResult], repeats: int) -> tuple[float, BacktestResult]:
    times: list[float] = []
    result: BacktestResult | None = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = call()
        times.append((time.perf_counter() - started) * 1000.0)
    assert result is not None
    return float(statistics.median(times)), result


def benchmark_backtest_case(case: BacktestCase, *, seed: int = 20261229) -> dict[str, Any]:
    returns = generate_returns(case.periods, case.assets, seed)
    options = dict(
        lookback=case.lookback,
        rebalance_every=case.rebalance_every,
        risk_aversion=2.0,
        cost_bps=10.0,
        backend=case.backend,
        **_case_options(case),
    )
    # Warm up both code paths (also compiles/caches anything the solver uses).
    run_backtest_reference(returns, **options)
    run_backtest(returns, **options)

    reference_ms, reference = _time_call(lambda: run_backtest_reference(returns, **options), case.repeats)
    batch_ms, batch = _time_call(lambda: run_backtest(returns, **options), case.repeats)
    parity = _parity(batch, reference)
    return {
        "name": case.name,
        "config": {
            **asdict(case),
            "options": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in options.items()},
        },
        "online_reference_ms": reference_ms,
        "batch_vectorized_ms": batch_ms,
        "speedup": reference_ms / batch_ms if batch_ms > 0 else float("inf"),
        "parity": parity,
    }


def benchmark_drift_kernel(spec: dict[str, Any] = KERNEL_CASE) -> dict[str, Any]:
    rng = np.random.default_rng(spec["seed"])
    blocks = spec["blocks"]
    block_size = spec["block_size"]
    assets = spec["assets"]
    weight_sets = rng.dirichlet(np.ones(assets), size=blocks)
    return_blocks = rng.normal(0.0004, 0.012, (blocks, block_size, assets))
    durations: dict[str, list[float]] = {"sequential": [], "vectorized": []}
    max_return_diff = 0.0
    max_weight_diff = 0.0
    for _ in range(spec["repeats"]):
        for name, fn in (
            ("sequential", _compound_block_sequential),
            ("vectorized", compound_block),
        ):
            started = time.perf_counter()
            last_end: np.ndarray | None = None
            for index in range(blocks):
                period_returns, last_end = fn(weight_sets[index], return_blocks[index])
            durations[name].append((time.perf_counter() - started) * 1000.0)
    # Deterministic parity pass over all blocks.
    for index in range(blocks):
        pr_vec, w_vec = compound_block(weight_sets[index], return_blocks[index])
        pr_seq, w_seq = _compound_block_sequential(weight_sets[index], return_blocks[index])
        max_return_diff = max(max_return_diff, float(np.max(np.abs(pr_vec - pr_seq))))
        max_weight_diff = max(max_weight_diff, float(np.max(np.abs(w_vec - w_seq))))
    if max_return_diff > 1e-9 or max_weight_diff > 1e-9:
        raise RuntimeError(
            f"drift kernel disagrees: returns {max_return_diff}, weights {max_weight_diff}"
        )
    sequential_ms = float(statistics.median(durations["sequential"]))
    vectorized_ms = float(statistics.median(durations["vectorized"]))
    return {
        "config": {**spec, "seconds_of_data": blocks * block_size / 252.0},
        "sequential_ms": sequential_ms,
        "vectorized_ms": vectorized_ms,
        "speedup": sequential_ms / vectorized_ms if vectorized_ms > 0 else float("inf"),
        "max_abs_period_return_diff": max_return_diff,
        "max_abs_end_weight_diff": max_weight_diff,
    }


def benchmark(
    cases: tuple[BacktestCase, ...] = DEFAULT_CASES,
    *,
    seed: int = 20261229,
    kernel_spec: dict[str, Any] = KERNEL_CASE,
) -> dict[str, Any]:
    backtest_rows = []
    for case in cases:
        if case.backend == "native" and not native_available():
            backtest_rows.append({"name": case.name, "available": False})
            continue
        backtest_rows.append(benchmark_backtest_case(case, seed=seed))
    return {
        "meta": {
            "benchmark": "invest-opt-engine/backtest-vectorization",
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "native_available": native_available(),
            "note": (
                "Synthetic factor-model returns; median wall-clock milliseconds over the "
                "configured repeats; timings are machine-specific and shared-machine noise "
                "can move them between runs."
            ),
        },
        "drift_kernel": benchmark_drift_kernel(kernel_spec),
        "backtest": backtest_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark vectorized vs sequential walk-forward backtest")
    parser.add_argument("--repeats", type=int, default=0, help="override repeats for every backtest case")
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--out", default="results/backtest_benchmark.json")
    args = parser.parse_args(argv)
    cases = tuple(
        BacktestCase(**{**asdict(case), "repeats": args.repeats}) if args.repeats > 0 else case
        for case in DEFAULT_CASES
    )
    report = benchmark(cases, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
