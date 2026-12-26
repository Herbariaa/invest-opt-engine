"""Mean-variance portfolio QP: Python reference implementation.

Problem
-------
    minimize    0.5 * w^T Σ w - risk_aversion * mu^T w
    subject to  sum(w) = 1,  lower <= w <= upper

The feasible set is a box intersected with the unit simplex.  The Euclidean
projection onto it has a closed-form bisection (step-size shift), so the
problem is solved with accelerated projected gradient (FISTA) plus adaptive
restart.  The identical algorithm is implemented in C++ in ``cpp/solver.cpp``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .native import native_available, native_solve


@dataclass(slots=True)
class OptimizationResult:
    weights: np.ndarray
    objective: float
    expected_return: float
    volatility: float
    sharpe: float | None
    risk_aversion: float
    iterations: int
    converged: bool
    backend: str
    kkt_residual: float
    message: str = "ok"


def project_box_simplex(v: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Euclidean projection of ``v`` onto ``{w: sum(w)=1, lower <= w <= upper}``."""
    v = np.asarray(v, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    n = v.shape[0]
    if lower.shape != (n,) or upper.shape != (n,):
        raise ValueError("v, lower and upper must have the same length")
    if np.any(lower > upper):
        raise ValueError("lower cannot exceed upper")
    if lower.sum() > 1.0 + 1e-12 or upper.sum() < 1.0 - 1e-12:
        raise ValueError("infeasible bounds: sum(lower) <= 1 <= sum(upper) is required")

    lo = float(np.min(v - upper)) - 1.0
    hi = float(np.max(v - lower)) + 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        total = float(np.clip(v - mid, lower, upper).sum())
        if total > 1.0:
            lo = mid
        else:
            hi = mid
    return np.clip(v - hi, lower, upper)


def validate_inputs(
    mu: np.ndarray, cov: np.ndarray, lower: np.ndarray, upper: np.ndarray, risk_aversion: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu = np.asarray(mu, dtype=np.float64).reshape(-1)
    cov = np.asarray(cov, dtype=np.float64)
    n = mu.shape[0]
    if n == 0:
        raise ValueError("mu must not be empty")
    if cov.shape != (n, n):
        raise ValueError(f"cov must have shape ({n}, {n})")
    lower = np.asarray(lower, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper, dtype=np.float64).reshape(-1)
    if lower.shape != (n,) or upper.shape != (n,):
        raise ValueError("lower and upper must have shape (n,)")
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(cov)):
        raise ValueError("mu and cov must be finite")
    if np.max(np.abs(cov - cov.T)) > 1e-8 * max(1.0, float(np.max(np.abs(cov)))):
        raise ValueError("cov must be symmetric")
    if np.any(lower > upper):
        raise ValueError("lower cannot exceed upper")
    if lower.sum() > 1.0 + 1e-9 or upper.sum() < 1.0 - 1e-9:
        raise ValueError("infeasible bounds: sum(lower) <= 1 <= sum(upper) is required")
    if not math.isfinite(risk_aversion) or risk_aversion < 0.0:
        raise ValueError("risk_aversion must be finite and non-negative")
    cov = (cov + cov.T) / 2.0
    return mu, cov, lower, upper


def _max_eigenvalue(cov: np.ndarray, *, max_iter: int = 200, tol: float = 1e-10) -> float:
    """Power iteration for the largest eigenvalue of a symmetric PSD matrix."""
    n = cov.shape[0]
    vector = np.full(n, 1.0 / math.sqrt(n))
    eigenvalue = 0.0
    for _ in range(max_iter):
        product = cov @ vector
        norm = float(np.linalg.norm(product))
        if norm <= 1e-15:
            return 0.0
        vector = product / norm
        new_eigenvalue = float(vector @ cov @ vector)
        if abs(new_eigenvalue - eigenvalue) <= tol * max(1.0, new_eigenvalue):
            eigenvalue = new_eigenvalue
            break
        eigenvalue = new_eigenvalue
    return max(eigenvalue, 0.0)


def objective(w: np.ndarray, mu: np.ndarray, cov: np.ndarray, risk_aversion: float) -> float:
    return float(0.5 * w @ cov @ w - risk_aversion * (mu @ w))


def _result(
    w: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float,
    *,
    iterations: int,
    converged: bool,
    backend: str,
    kkt_residual: float,
) -> OptimizationResult:
    expected_return = float(mu @ w)
    variance = max(0.0, float(w @ cov @ w))
    volatility = math.sqrt(variance)
    sharpe = expected_return / volatility if volatility > 1e-12 else None
    return OptimizationResult(
        weights=w,
        objective=objective(w, mu, cov, risk_aversion),
        expected_return=expected_return,
        volatility=volatility,
        sharpe=sharpe,
        risk_aversion=float(risk_aversion),
        iterations=int(iterations),
        converged=bool(converged),
        backend=backend,
        kkt_residual=float(kkt_residual),
    )


def solve_python(
    mu: np.ndarray,
    cov: np.ndarray,
    *,
    risk_aversion: float = 1.0,
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
    max_iter: int = 5000,
    tol: float = 1e-9,
) -> OptimizationResult:
    """Solve the mean-variance QP with FISTA and adaptive restart."""
    n = np.asarray(mu, dtype=np.float64).reshape(-1).shape[0]
    lower = np.broadcast_to(np.asarray(lower, dtype=np.float64), (n,)).copy()
    upper = np.broadcast_to(np.asarray(upper, dtype=np.float64), (n,)).copy()
    mu, cov, lower, upper = validate_inputs(mu, cov, lower, upper, risk_aversion)
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")
    if tol <= 0:
        raise ValueError("tol must be positive")

    lipschitz = _max_eigenvalue(cov)
    step = 1.0 / lipschitz if lipschitz > 1e-15 else 1.0
    w = project_box_simplex(np.full(n, 1.0 / n), lower, upper)
    y = w.copy()
    momentum = 1.0
    previous_objective = objective(w, mu, cov, risk_aversion)
    iterations = 0
    converged = False

    for iteration in range(1, max_iter + 1):
        iterations = iteration
        gradient = cov @ y - risk_aversion * mu
        candidate = project_box_simplex(y - step * gradient, lower, upper)
        candidate_objective = objective(candidate, mu, cov, risk_aversion)
        if candidate_objective > previous_objective + 1e-12:
            # Function-value restart: fall back to a plain projected step.
            y = w.copy()
            momentum = 1.0
            gradient = cov @ y - risk_aversion * mu
            candidate = project_box_simplex(y - step * gradient, lower, upper)
            candidate_objective = objective(candidate, mu, cov, risk_aversion)
        diff = float(np.max(np.abs(candidate - w)))
        # Gradient restart (O'Donoghue & Candes) when momentum opposes progress.
        if float((y - candidate) @ (candidate - w)) > 0.0:
            momentum = 1.0
            y = candidate.copy()
        else:
            next_momentum = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * momentum * momentum))
            y = candidate + ((momentum - 1.0) / next_momentum) * (candidate - w)
            momentum = next_momentum
        w = candidate
        previous_objective = candidate_objective
        if diff < tol:
            converged = True
            break

    grad_at_solution = cov @ w - risk_aversion * mu
    kkt = float(np.max(np.abs(w - project_box_simplex(w - step * grad_at_solution, lower, upper))) / step)
    return _result(
        w,
        mu,
        cov,
        risk_aversion,
        iterations=iterations,
        converged=converged,
        backend="python",
        kkt_residual=kkt,
    )


def solve(
    mu: np.ndarray,
    cov: np.ndarray,
    *,
    risk_aversion: float = 1.0,
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
    backend: str = "auto",
    max_iter: int = 5000,
    tol: float = 1e-9,
) -> OptimizationResult:
    """Solve with ``backend`` in ``{auto, python, native}``.

    ``auto`` uses the compiled C++ core when the shared library is present and
    falls back to the pure-Python reference otherwise.
    """
    if backend not in {"auto", "python", "native"}:
        raise ValueError("backend must be one of: auto, python, native")
    n = np.asarray(mu, dtype=np.float64).reshape(-1).shape[0]
    lower_array = np.broadcast_to(np.asarray(lower, dtype=np.float64), (n,)).astype(np.float64).copy()
    upper_array = np.broadcast_to(np.asarray(upper, dtype=np.float64), (n,)).astype(np.float64).copy()
    mu_array, cov_array, lower_array, upper_array = validate_inputs(
        mu, cov, lower_array, upper_array, risk_aversion
    )
    use_native = backend == "native" or (backend == "auto" and native_available())
    if backend == "native" and not native_available():
        raise RuntimeError(
            "native backend requested but liboptengine was not found; run `make` in the repo root"
        )
    if not use_native:
        return solve_python(
            mu_array,
            cov_array,
            risk_aversion=risk_aversion,
            lower=lower_array,
            upper=upper_array,
            max_iter=max_iter,
            tol=tol,
        )

    weights, iterations, converged, message = native_solve(
        mu_array,
        cov_array,
        lower_array,
        upper_array,
        risk_aversion=risk_aversion,
        max_iter=max_iter,
        tol=tol,
    )
    lipschitz = _max_eigenvalue(cov_array)
    step = 1.0 / lipschitz if lipschitz > 1e-15 else 1.0
    grad_at_solution = cov_array @ weights - risk_aversion * mu_array
    kkt = float(
        np.max(np.abs(weights - project_box_simplex(weights - step * grad_at_solution, lower_array, upper_array)))
        / step
    )
    result = _result(
        weights,
        mu_array,
        cov_array,
        risk_aversion,
        iterations=iterations,
        converged=converged,
        backend="native",
        kkt_residual=kkt,
    )
    result.message = message
    return result


def trace_frontier(
    mu: np.ndarray,
    cov: np.ndarray,
    *,
    risk_aversions: list[float] | np.ndarray | None = None,
    n_points: int = 10,
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
    backend: str = "auto",
) -> list[OptimizationResult]:
    """Efficient-frontier trace by sweeping the risk-aversion coefficient."""
    if risk_aversions is None:
        if n_points < 2:
            raise ValueError("n_points must be at least 2")
        risk_aversions = np.geomspace(1e-3, 1e2, n_points)
    return [
        solve(
            mu,
            cov,
            risk_aversion=float(lam),
            lower=lower,
            upper=upper,
            backend=backend,
        )
        for lam in risk_aversions
    ]
