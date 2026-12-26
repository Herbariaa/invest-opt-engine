"""invest-opt-engine: constrained mean-variance optimization from Python to C++ to API."""

from .backtest import BacktestResult, max_drawdown, run_backtest
from .covariance import sample_covariance, shrink_covariance
from .native import native_available
from .optimizer import (
    OptimizationResult,
    project_box_simplex,
    solve,
    solve_python,
    trace_frontier,
)

__all__ = [
    "BacktestResult",
    "OptimizationResult",
    "max_drawdown",
    "native_available",
    "project_box_simplex",
    "run_backtest",
    "sample_covariance",
    "shrink_covariance",
    "solve",
    "solve_python",
    "trace_frontier",
]
__version__ = "0.1.0"
