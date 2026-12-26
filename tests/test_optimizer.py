from __future__ import annotations

import numpy as np
import pytest

from optengine import project_box_simplex, solve, solve_python, trace_frontier
from optengine.optimizer import _max_eigenvalue


def _random_problem(rng: np.random.Generator, n: int):
    k = int(rng.integers(1, 5))
    loadings = rng.normal(size=(n, k))
    cov = loadings @ loadings.T / n + np.eye(n) * rng.uniform(0.02, 0.2)
    mu = rng.normal(0.0, 0.15, n)
    lower = np.zeros(n)
    upper = np.full(n, max(0.5, 1.1 / n))
    return mu, cov, lower, upper


# ------------------------------------------------------------------ projection
def test_projection_satisfies_simplex_and_bounds() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(2, 12))
        v = rng.normal(size=n) * 3
        lower = np.zeros(n)
        upper = np.full(n, 0.6)
        w = project_box_simplex(v, lower, upper)
        assert abs(float(w.sum()) - 1.0) < 1e-8
        assert np.all(w >= lower - 1e-12) and np.all(w <= upper + 1e-12)


def test_projection_is_idempotent_and_optimal_for_feasible_points() -> None:
    v = np.array([0.4, 0.3, 0.5])
    lower, upper = np.zeros(3), np.ones(3) * 0.6
    w = project_box_simplex(v, lower, upper)
    assert np.allclose(project_box_simplex(w, lower, upper), w, atol=1e-9)
    # Projection is a contraction and never increases distance to any feasible point.
    feasible = np.array([0.5, 0.5, 0.0])
    assert np.linalg.norm(w - feasible) <= np.linalg.norm(v - feasible) + 1e-12


def test_infeasible_bounds_raise() -> None:
    v = np.array([0.5, 0.5])
    with pytest.raises(ValueError):
        project_box_simplex(v, np.array([0.7, 0.7]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        project_box_simplex(v, np.array([0.0, 0.0]), np.array([0.3, 0.3]))
    with pytest.raises(ValueError):
        project_box_simplex(v, np.array([0.8, 0.0]), np.array([0.5, 1.0]))


# -------------------------------------------------------------------- optimizer
def test_min_variance_identity_covariance_gives_equal_weights() -> None:
    result = solve_python(np.zeros(4), np.eye(4), risk_aversion=0.0)
    assert result.converged
    assert np.allclose(result.weights, 0.25, atol=1e-7)
    assert result.volatility == pytest.approx(0.5, abs=1e-7)


def test_solution_is_feasible_and_optimal_via_kkt() -> None:
    rng = np.random.default_rng(3)
    for _ in range(15):
        mu, cov, lower, upper = _random_problem(rng, n=int(rng.integers(2, 12)))
        lam = float(rng.uniform(0.0, 4.0))
        result = solve(mu, cov, risk_aversion=lam, lower=lower, upper=upper, backend="python")
        assert result.converged, result.message
        w = result.weights
        assert abs(float(w.sum()) - 1.0) < 1e-8
        assert np.all(w >= lower - 1e-9) and np.all(w <= upper + 1e-9)
        # Projected-gradient mapping norm is a KKT certificate.
        lipschitz = _max_eigenvalue(cov)
        step = 1.0 / lipschitz
        gradient = cov @ w - lam * mu
        mapped = project_box_simplex(w - step * gradient, lower, upper)
        assert np.max(np.abs(w - mapped)) / step < 1e-6
        # No feasible perturbation improves the objective: check against a few random feasible points.
        for _ in range(5):
            candidate = project_box_simplex(rng.normal(size=w.shape), lower, upper)
            assert result.objective <= float(0.5 * candidate @ cov @ candidate - lam * (mu @ candidate)) + 1e-7


def test_zero_covariance_reduces_to_linear_program_over_simplex() -> None:
    mu = np.array([0.1, 0.5, 0.2])
    cov = np.zeros((3, 3))
    result = solve(mu, cov, risk_aversion=1.0, upper=0.6, backend="python")
    assert result.converged
    assert np.allclose(result.weights, [0.0, 0.6, 0.4], atol=1e-6)


def test_bounds_are_respected_and_risk_aversion_moves_to_higher_return() -> None:
    rng = np.random.default_rng(11)
    mu, cov, _, _ = _random_problem(rng, 6)
    lower, upper = np.zeros(6), np.full(6, 0.4)
    conservative = solve(mu, cov, risk_aversion=0.01, lower=lower, upper=upper)
    aggressive = solve(mu, cov, risk_aversion=10.0, lower=lower, upper=upper)
    assert conservative.volatility <= aggressive.volatility + 1e-9
    assert aggressive.expected_return >= conservative.expected_return - 1e-9
    assert np.all(conservative.weights <= 0.4 + 1e-9)
    assert np.all(conservative.weights >= -1e-12)


def test_invalid_inputs_raise() -> None:
    mu = np.array([0.1, 0.2])
    cov = np.eye(2)
    with pytest.raises(ValueError):
        solve(mu, np.eye(3))
    with pytest.raises(ValueError):
        solve(mu, np.array([[1.0, 0.5], [0.0, 1.0]]))  # asymmetric
    with pytest.raises(ValueError):
        solve(mu, cov, lower=np.array([0.8, 0.8]))
    with pytest.raises(ValueError):
        solve(mu, cov, risk_aversion=-1.0)
    with pytest.raises(ValueError):
        solve(mu, cov, backend="numpy")


def test_frontier_trace_is_ordered_by_risk() -> None:
    rng = np.random.default_rng(5)
    mu, cov, _, _ = _random_problem(rng, 5)
    points = trace_frontier(mu, cov, n_points=6, lower=0.0, upper=0.5)
    assert len(points) == 6
    assert all(p.converged for p in points)
    volatilities = [p.volatility for p in points]
    assert all(a <= b + 1e-7 for a, b in zip(volatilities, volatilities[1:]))
    returns = [p.expected_return for p in points]
    assert all(a <= b + 1e-6 for a, b in zip(returns, returns[1:]))
