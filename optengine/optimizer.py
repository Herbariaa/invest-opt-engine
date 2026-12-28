"""Mean-variance portfolio QP: Python reference implementation and constrained path.

Problem
-------
    minimize    0.5 * w^T Σ w - risk_aversion * mu^T w
    subject to  sum(w) = 1,  lower <= w <= upper
                sector_exposure @ w <= sector_upper          (optional)
                ||w - previous_weights||_1 <= turnover_limit  (optional)

The feasible set of the base problem is a box intersected with the unit
simplex.  The Euclidean projection onto it has a closed-form bisection
(step-size shift), so the problem is solved with accelerated projected
gradient (FISTA) plus adaptive restart.  The identical algorithm is
implemented in C++ in ``cpp/solver.cpp``.

Sector and turnover constraints break the closed-form projection.  When either
is active the QP is handed to OSQP (dense upper-triangular P, sparse A, ADMM
with polishing), which returns primal and dual variables; the KKT residual is
recomputed here from those multipliers.  The turnover L1 ball is linearised
with the standard epigraph lift ``t_i >= w_i - previous_i``, ``t >= 0``,
``sum(t) <= turnover_limit / 2`` (valid because both portfolios sum to one,
so ``sum|w - previous| = 2 * sum((w - previous)_+)``).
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
    max_iter: int = 20000,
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


def _validate_side_constraints(
    n: int,
    sector_exposure: np.ndarray | None,
    sector_upper: np.ndarray | float | None,
    turnover_limit: float | None,
    previous_weights: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None, float | None, np.ndarray | None]:
    """Validate sector-exposure and turnover inputs; ``None`` means inactive."""
    exposure = upper = None
    if sector_exposure is not None:
        exposure = np.asarray(sector_exposure, dtype=np.float64)
        if exposure.ndim != 2 or exposure.shape[0] == 0 or exposure.shape[1] != n:
            raise ValueError(f"sector_exposure must have shape (n_sectors, {n}) with n_sectors >= 1")
        if not np.all(np.isfinite(exposure)):
            raise ValueError("sector_exposure must be finite")
        if sector_upper is None:
            raise ValueError("sector_upper is required when sector_exposure is provided")
        upper = np.asarray(sector_upper, dtype=np.float64).reshape(-1)
        if upper.size == 1:
            upper = np.full(exposure.shape[0], float(upper[0]))
        if upper.shape != (exposure.shape[0],):
            raise ValueError("sector_upper must be a scalar or have one entry per sector")
        if not np.all(np.isfinite(upper)):
            raise ValueError("sector_upper must be finite")
    elif sector_upper is not None:
        raise ValueError("sector_upper requires sector_exposure")

    limit = None
    previous = None
    if turnover_limit is not None:
        limit = float(turnover_limit)
        if not math.isfinite(limit) or limit < 0.0:
            raise ValueError("turnover_limit must be finite and non-negative")
        if previous_weights is None:
            previous = np.full(n, 1.0 / n)
        else:
            previous = np.asarray(previous_weights, dtype=np.float64).reshape(-1)
            if previous.shape != (n,):
                raise ValueError(f"previous_weights must have shape ({n},)")
            if not np.all(np.isfinite(previous)):
                raise ValueError("previous_weights must be finite")
            if abs(float(previous.sum()) - 1.0) > 1e-8:
                raise ValueError("previous_weights must sum to 1")
            previous = previous.copy()
    return exposure, upper, limit, previous


def _osqp_kkt_residual(
    solution: object,
    full_p: np.ndarray,
    q: np.ndarray,
    a_matrix: object,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """KKT residual of an OSQP QP from its primal and dual variables.

    Returns max(stationarity, primal violation, complementarity); stationarity
    uses ``P_full x + q + A^T y`` with the symmetric P.
    """
    x = np.asarray(solution.x, dtype=np.float64)
    y = np.asarray(solution.y, dtype=np.float64)
    slack = np.asarray(a_matrix @ x, dtype=np.float64).reshape(-1)
    stationarity = float(np.max(np.abs(full_p @ x + q + a_matrix.T @ y)))
    primal = float(
        max(
            0.0,
            float(np.max(np.where(np.isfinite(lower), lower - slack, 0.0))),
            float(np.max(np.where(np.isfinite(upper), slack - upper, 0.0))),
        )
    )
    complementarity = 0.0
    positive = y > 0
    negative = y < 0
    finite_upper = np.isfinite(upper) & positive
    finite_lower = np.isfinite(lower) & negative
    if np.any(finite_upper):
        complementarity = max(complementarity, float(np.max(np.abs(y[finite_upper] * (upper[finite_upper] - slack[finite_upper])))))
    if np.any(finite_lower):
        complementarity = max(complementarity, float(np.max(np.abs(y[finite_lower] * (slack[finite_lower] - lower[finite_lower])))))
    return max(stationarity, primal, complementarity)


def solve_osqp(
    mu: np.ndarray,
    cov: np.ndarray,
    *,
    risk_aversion: float = 1.0,
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
    sector_exposure: np.ndarray | None = None,
    sector_upper: np.ndarray | float | None = None,
    turnover_limit: float | None = None,
    previous_weights: np.ndarray | None = None,
    max_iter: int = 20000,
    tol: float = 1e-9,
) -> OptimizationResult:
    """Solve the QP with OSQP; the only path that supports general constraints.

    ``sector_exposure`` (shape ``(n_sectors, n)``) with ``sector_upper`` adds
    ``S w <= s_max``; ``turnover_limit`` with optional ``previous_weights``
    (default: equal weights) adds ``||w - w_prev||_1 <= turnover_limit``.
    Both constraints are independently optional.
    """
    try:
        import osqp
        import scipy.sparse as sp
    except ImportError as exc:  # pragma: no cover - core dependency, guarded for clarity
        raise RuntimeError("OSQP path requires `pip install -e '.[bench]'` (osqp + scipy)") from exc

    n = np.asarray(mu, dtype=np.float64).reshape(-1).shape[0]
    lower_array = np.broadcast_to(np.asarray(lower, dtype=np.float64), (n,)).astype(np.float64).copy()
    upper_array = np.broadcast_to(np.asarray(upper, dtype=np.float64), (n,)).astype(np.float64).copy()
    mu, cov, lower_array, upper_array = validate_inputs(mu, cov, lower_array, upper_array, risk_aversion)
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")
    if tol <= 0:
        raise ValueError("tol must be positive")
    exposure, sector_caps, limit, previous = _validate_side_constraints(
        n, sector_exposure, sector_upper, turnover_limit, previous_weights
    )
    has_turnover = limit is not None
    n_vars = 2 * n if has_turnover else n

    if has_turnover:
        full_p = np.zeros((n_vars, n_vars))
        full_p[:n, :n] = cov
        p_matrix = sp.block_diag([sp.triu(sp.csc_matrix(cov)), sp.csc_matrix((n, n))], format="csc")
        q = np.concatenate([-risk_aversion * mu, np.zeros(n)])
    else:
        full_p = cov
        p_matrix = sp.csc_matrix(np.triu(cov))
        q = -risk_aversion * mu

    eye = sp.eye(n, format="csc")
    zeros_square = sp.csc_matrix((n, n))
    zero_row = sp.csc_matrix((1, n))
    rows: list[object] = []
    row_lower: list[np.ndarray] = []
    row_upper: list[np.ndarray] = []

    def add(matrix: object, lo: float | np.ndarray, hi: float | np.ndarray) -> None:
        rows.append(matrix)
        size = matrix.shape[0]
        row_lower.append(np.broadcast_to(np.asarray(lo, dtype=np.float64), (size,)).copy())
        row_upper.append(np.broadcast_to(np.asarray(hi, dtype=np.float64), (size,)).copy())

    budget = sp.csc_matrix(np.ones((1, n)))
    add(sp.hstack([budget, zero_row], format="csc") if has_turnover else budget, 1.0, 1.0)
    add(sp.hstack([eye, zeros_square], format="csc") if has_turnover else eye, lower_array, upper_array)
    if exposure is not None:
        s_matrix = sp.csc_matrix(exposure)
        add(sp.hstack([s_matrix, sp.csc_matrix((exposure.shape[0], n))], format="csc") if has_turnover else s_matrix, -np.inf, sector_caps)
    if has_turnover:
        # t_i >= w_i - previous_i, t_i >= 0, sum(t) <= limit / 2.
        add(sp.hstack([eye, -eye], format="csc"), -np.inf, previous)
        add(sp.hstack([zeros_square, -eye], format="csc"), -np.inf, 0.0)
        add(sp.hstack([sp.csc_matrix((1, n)), budget], format="csc"), -np.inf, 0.5 * limit)

    a_matrix = sp.vstack(rows, format="csc")
    l_vector = np.concatenate(row_lower)
    u_vector = np.concatenate(row_upper)
    eps = min(tol, 1e-8)
    solver = osqp.OSQP()
    solver.setup(
        P=p_matrix,
        q=q,
        A=a_matrix,
        l=l_vector,
        u=u_vector,
        verbose=False,
        eps_abs=eps,
        eps_rel=eps,
        max_iter=int(max_iter),
        polishing=True,
    )
    solution = solver.solve(raise_error=False)
    status = str(solution.info.status)
    if status == "primal infeasible":
        raise ValueError("infeasible constraints: no portfolio satisfies bounds, sector and turnover limits")
    if status == "dual infeasible":
        raise ValueError("problem is unbounded below; covariance must be positive semidefinite")
    x = np.asarray(solution.x, dtype=np.float64)
    weights = x[:n].copy()
    if weights.shape != (n,) or not np.all(np.isfinite(weights)):
        raise RuntimeError(f"OSQP returned an invalid solution (status: {status})")
    converged = status == "solved"
    kkt = _osqp_kkt_residual(solution, full_p, q, a_matrix, l_vector, u_vector)
    result = _result(
        weights,
        mu,
        cov,
        risk_aversion,
        iterations=int(solution.info.iter),
        converged=converged,
        backend="osqp",
        kkt_residual=kkt,
    )
    result.message = "ok" if converged else status
    return result


def solve(
    mu: np.ndarray,
    cov: np.ndarray,
    *,
    risk_aversion: float = 1.0,
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
    sector_exposure: np.ndarray | None = None,
    sector_upper: np.ndarray | float | None = None,
    turnover_limit: float | None = None,
    previous_weights: np.ndarray | None = None,
    backend: str = "auto",
    max_iter: int = 20000,
    tol: float = 1e-9,
) -> OptimizationResult:
    """Solve with ``backend`` in ``{auto, python, native, osqp}``.

    ``auto`` uses the compiled C++ core when the shared library is present and
    falls back to the pure-Python reference otherwise.  Sector-exposure and
    turnover constraints are only supported by the OSQP path: when either is
    active ``auto``/``python``/``osqp`` all use OSQP (the result reports
    ``backend="osqp"``) and ``native`` raises ``ValueError``.
    """
    if backend not in {"auto", "python", "native", "osqp"}:
        raise ValueError("backend must be one of: auto, python, native, osqp")
    n = np.asarray(mu, dtype=np.float64).reshape(-1).shape[0]
    lower_array = np.broadcast_to(np.asarray(lower, dtype=np.float64), (n,)).astype(np.float64).copy()
    upper_array = np.broadcast_to(np.asarray(upper, dtype=np.float64), (n,)).astype(np.float64).copy()
    mu_array, cov_array, lower_array, upper_array = validate_inputs(
        mu, cov, lower_array, upper_array, risk_aversion
    )
    exposure, sector_caps, limit, previous = _validate_side_constraints(
        n, sector_exposure, sector_upper, turnover_limit, previous_weights
    )
    has_side_constraints = exposure is not None or limit is not None
    if has_side_constraints:
        if backend == "native":
            raise ValueError(
                "native backend does not support sector exposure or turnover constraints; "
                "use backend='auto', 'python' or 'osqp'"
            )
        return solve_osqp(
            mu_array,
            cov_array,
            risk_aversion=risk_aversion,
            lower=lower_array,
            upper=upper_array,
            sector_exposure=exposure,
            sector_upper=sector_caps,
            turnover_limit=limit,
            previous_weights=previous,
            max_iter=max_iter,
            tol=tol,
        )
    if backend == "osqp":
        return solve_osqp(
            mu_array,
            cov_array,
            risk_aversion=risk_aversion,
            lower=lower_array,
            upper=upper_array,
            max_iter=max_iter,
            tol=tol,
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
    sector_exposure: np.ndarray | None = None,
    sector_upper: np.ndarray | float | None = None,
    turnover_limit: float | None = None,
    previous_weights: np.ndarray | None = None,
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
            sector_exposure=sector_exposure,
            sector_upper=sector_upper,
            turnover_limit=turnover_limit,
            previous_weights=previous_weights,
            backend=backend,
        )
        for lam in risk_aversions
    ]
