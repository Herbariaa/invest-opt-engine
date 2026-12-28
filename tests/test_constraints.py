"""Sector-exposure and turnover constraints (issue #1).

The constrained QP is solved by OSQP; tests check analytic boundary solutions,
a common KKT residual recomputed from primal/dual variables, feasibility,
independent SLSQP solves and the toggle/validation/API surface.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import LinearConstraint, minimize

from optengine import solve, solve_osqp, trace_frontier

SECTORS = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
MU4 = np.array([1.0, 1.0, 0.0, 0.0])
PREVIOUS = np.array([0.7, 0.1, 0.1, 0.1])


def _objective(w: np.ndarray, mu: np.ndarray, cov: np.ndarray, lam: float) -> float:
    return float(0.5 * w @ cov @ w - lam * (mu @ w))


def _random_problem(rng: np.random.Generator, n: int):
    k = int(rng.integers(1, 5))
    loadings = rng.normal(size=(n, k))
    cov = loadings @ loadings.T / n + np.eye(n) * rng.uniform(0.03, 0.25)
    mu = rng.normal(0.1, 0.08, n)
    lower = np.zeros(n)
    upper = np.full(n, max(0.45, 1.1 / n))
    return mu, cov, lower, upper


def _sector_matrix(rng: np.random.Generator, n: int, n_sectors: int) -> np.ndarray:
    """One-hot sector membership matrix (each asset belongs to one sector)."""
    membership = rng.integers(0, n_sectors, n)
    matrix = np.zeros((n_sectors, n))
    matrix[membership, np.arange(n)] = 1.0
    return matrix


def _slsqp_objective(mu, cov, lower, upper, lam, sector, caps, limit, previous) -> float | None:
    """Independent oracle: direct SLSQP solve of the same QP."""
    n = len(mu)
    if limit is None:
        bounds = list(zip(lower, upper))
        constraints = [
            LinearConstraint(np.ones((1, n)), 1.0, 1.0),
        ]
        if sector is not None:
            constraints.append(LinearConstraint(sector, -np.inf, caps))
        objective = lambda w: _objective(w, mu, cov, lam)
        start = np.full(n, 1.0 / n)
    else:
        bounds = list(zip(lower, upper)) + [(0.0, None)] * n
        pad = np.zeros((1, n))
        constraints = [LinearConstraint(np.hstack([np.ones((1, n)), pad]), 1.0, 1.0)]
        if sector is not None:
            constraints.append(LinearConstraint(np.hstack([sector, np.zeros((sector.shape[0], n))]), -np.inf, caps))
        constraints.append(LinearConstraint(np.hstack([np.eye(n), -np.eye(n)]), -np.inf, previous))
        constraints.append(LinearConstraint(np.hstack([np.zeros((1, n)), np.ones((1, n))]), -np.inf, 0.5 * limit))
        objective = lambda x: _objective(x[:n], mu, cov, lam)
        start = np.concatenate([np.full(n, 1.0 / n), np.zeros(n)])
    result = minimize(objective, start, method="SLSQP", bounds=bounds, constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 2000})
    return float(result.fun) if result.success else None


# ------------------------------------------------------------------ analytic
def test_sector_cap_binds_and_matches_analytic_solution() -> None:
    mu, cov = MU4, np.eye(4)
    baseline = solve(mu, cov, risk_aversion=1.0, backend="python")
    assert np.allclose(baseline.weights, [0.5, 0.5, 0.0, 0.0], atol=1e-7)
    assert (SECTORS @ baseline.weights)[0] > 0.4

    result = solve(mu, cov, risk_aversion=1.0, sector_exposure=SECTORS, sector_upper=[0.4, 0.6], backend="python")
    assert result.backend == "osqp"
    assert result.converged and result.message == "ok"
    # By symmetry each sector splits equally; sector A is capped at 0.4.
    assert np.allclose(result.weights, [0.2, 0.2, 0.3, 0.3], atol=1e-7)
    exposure = SECTORS @ result.weights
    assert np.all(exposure <= np.array([0.4, 0.6]) + 1e-8)
    assert exposure[0] == pytest.approx(0.4, abs=1e-8)  # binding boundary
    assert result.kkt_residual < 1e-7
    assert result.objective > baseline.objective  # the cap really restricts the optimum


def test_scalar_sector_cap_is_broadcast() -> None:
    result = solve(MU4, np.eye(4), risk_aversion=1.0, sector_exposure=SECTORS, sector_upper=0.6)
    assert np.all(SECTORS @ result.weights <= 0.6 + 1e-8)
    assert result.converged


# ------------------------------------------------------------------ turnover
def test_turnover_limit_is_binding_and_bounded() -> None:
    mu, cov = MU4, np.eye(4)
    baseline = solve(mu, cov, risk_aversion=1.0, backend="python")
    for limit in (0.05, 0.1, 0.2, 0.5):
        result = solve(mu, cov, risk_aversion=1.0, turnover_limit=limit, previous_weights=PREVIOUS)
        assert result.backend == "osqp" and result.converged
        w = result.weights
        assert abs(float(w.sum()) - 1.0) < 1e-8
        assert np.all(w >= -1e-9) and np.all(w <= 1.0 + 1e-9)
        turnover = float(np.abs(w - PREVIOUS).sum())
        assert turnover <= limit + 1e-8
        assert turnover == pytest.approx(limit, abs=1e-7)  # always binding here
        assert result.kkt_residual < 1e-7
        assert result.objective >= baseline.objective - 1e-9
    # A limit above the maximum long-only turnover (2) is a no-op.
    loose = solve(mu, cov, risk_aversion=1.0, turnover_limit=2.0, previous_weights=PREVIOUS)
    assert np.allclose(loose.weights, baseline.weights, atol=1e-7)


def test_zero_turnover_keeps_previous_weights_and_default_is_equal_weight() -> None:
    kept = solve(MU4, np.eye(4), risk_aversion=1.0, turnover_limit=0.0, previous_weights=PREVIOUS)
    assert np.allclose(kept.weights, PREVIOUS, atol=1e-8)
    assert kept.converged and kept.kkt_residual < 1e-7
    # Without previous_weights the solver starts from the equal-weight portfolio.
    noop = solve(MU4, np.eye(4), risk_aversion=1.0, turnover_limit=0.0)
    assert np.allclose(noop.weights, 0.25, atol=1e-8)


# -------------------------------------------------------------------- toggles
def test_constraints_toggle_independently() -> None:
    rng = np.random.default_rng(7)
    n = 8
    mu, cov, lower, upper = _random_problem(rng, n)
    # Four two-asset sectors; equal weights per sector (0.125 each, sector total 0.25)
    # are feasible for both constraints, so a turnover limit of 0.35 is feasible.
    sectors = np.zeros((4, n))
    for sector in range(4):
        sectors[sector, 2 * sector : 2 * sector + 2] = 1.0
    caps = np.full(4, 0.30)
    previous = np.full(n, 0.125)
    limit = 0.35

    baseline = solve(mu, cov, risk_aversion=2.0, lower=lower, upper=upper, backend="python")
    explicit_off = solve(mu, cov, risk_aversion=2.0, lower=lower, upper=upper, backend="python",
                         sector_exposure=None, sector_upper=None, turnover_limit=None, previous_weights=None)
    assert np.allclose(baseline.weights, explicit_off.weights, atol=1e-12)

    sector_only = solve(mu, cov, risk_aversion=2.0, lower=lower, upper=upper,
                        sector_exposure=sectors, sector_upper=caps)
    turnover_only = solve(mu, cov, risk_aversion=2.0, lower=lower, upper=upper,
                          turnover_limit=limit, previous_weights=previous)
    both = solve(mu, cov, risk_aversion=2.0, lower=lower, upper=upper,
                 sector_exposure=sectors, sector_upper=caps, turnover_limit=limit, previous_weights=previous)

    for result in (sector_only, turnover_only, both):
        assert result.backend == "osqp" and result.converged
        w = result.weights
        assert abs(float(w.sum()) - 1.0) < 1e-8
        assert np.all(w >= lower - 1e-8) and np.all(w <= upper + 1e-8)
        assert result.kkt_residual < 1e-6
    assert np.all(sectors @ sector_only.weights <= caps + 1e-8)
    assert np.abs(turnover_only.weights - previous).sum() <= limit + 1e-8
    assert np.all(sectors @ both.weights <= caps + 1e-8)
    assert np.abs(both.weights - previous).sum() <= limit + 1e-8
    # Adding a constraint can only make the optimum worse (or equal).
    assert both.objective >= sector_only.objective - 1e-7
    assert both.objective >= turnover_only.objective - 1e-7
    assert both.objective >= baseline.objective - 1e-7
    # The constraints are meaningful for this problem: each single constraint alone is violated by the baseline.
    assert np.max(sectors @ baseline.weights - caps) > 1e-3
    assert np.abs(baseline.weights - previous).sum() > limit + 1e-3


# ----------------------------------------------------------------- random KKT
def test_random_constrained_problems_are_feasible_with_small_kkt() -> None:
    rng = np.random.default_rng(42)
    for _ in range(25):
        n = int(rng.integers(4, 14))
        mu, cov, lower, upper = _random_problem(rng, n)
        sectors = _sector_matrix(rng, n, int(rng.integers(2, min(5, n) + 1)))
        feasible_point = np.full(n, 1.0 / n)  # equal weights are inside the box for these bounds
        # Caps and turnover limit are built around a known feasible portfolio.
        caps = sectors @ feasible_point + rng.uniform(0.02, 0.15, sectors.shape[0])
        previous = rng.dirichlet(np.ones(n))
        limit = float(np.abs(feasible_point - previous).sum()) * 1.15
        lam = float(rng.uniform(0.0, 4.0))

        result = solve(mu, cov, risk_aversion=lam, lower=lower, upper=upper,
                       sector_exposure=sectors, sector_upper=caps,
                       turnover_limit=limit, previous_weights=previous)
        w = result.weights
        assert result.converged, result.message
        assert abs(float(w.sum()) - 1.0) < 1e-8
        assert np.all(w >= lower - 1e-8) and np.all(w <= upper + 1e-8)
        assert np.max(sectors @ w - caps) <= 1e-8
        assert float(np.abs(w - previous).sum()) <= limit + 1e-8
        assert result.kkt_residual < 1e-6, result.kkt_residual
        assert result.volatility >= 0.0 and np.isfinite(result.expected_return)

        oracle = _slsqp_objective(mu, cov, lower, upper, lam, sectors, caps, limit, previous)
        if oracle is not None:
            assert result.objective <= oracle + 1e-5


def test_oracle_agrees_on_turnover_only_and_sector_only() -> None:
    rng = np.random.default_rng(3)
    mu, cov, lower, upper = _random_problem(rng, 6)
    sectors = _sector_matrix(rng, 6, 2)
    caps = np.full(2, 0.55)
    previous = rng.dirichlet(np.ones(6))
    cases = [
        dict(sector_exposure=sectors, sector_upper=caps),
        dict(turnover_limit=0.3, previous_weights=previous),
        dict(sector_exposure=sectors, sector_upper=0.55, turnover_limit=0.5, previous_weights=previous),
    ]
    for case in cases:
        result = solve(mu, cov, risk_aversion=1.5, lower=lower, upper=upper, **case)
        oracle = _slsqp_objective(
            mu, cov, lower, upper, 1.5,
            case.get("sector_exposure"), case.get("sector_upper"),
            case.get("turnover_limit"), case.get("previous_weights"),
        )
        assert oracle is not None
        assert result.objective == pytest.approx(oracle, abs=1e-5)


# ------------------------------------------------------------ backend / box
def test_box_only_osqp_matches_fista() -> None:
    rng = np.random.default_rng(11)
    for _ in range(15):
        n = int(rng.integers(2, 12))
        mu, cov, lower, upper = _random_problem(rng, n)
        lam = float(rng.uniform(0.0, 4.0))
        reference = solve(mu, cov, risk_aversion=lam, lower=lower, upper=upper, backend="python")
        via_osqp = solve(mu, cov, risk_aversion=lam, lower=lower, upper=upper, backend="osqp")
        direct = solve_osqp(mu, cov, risk_aversion=lam, lower=lower, upper=upper)
        assert via_osqp.backend == "osqp" and via_osqp.converged
        assert direct.backend == "osqp" and direct.converged
        assert np.max(np.abs(reference.weights - via_osqp.weights)) < 1e-6
        assert np.max(np.abs(via_osqp.weights - direct.weights)) < 1e-12
        assert abs(reference.objective - via_osqp.objective) < 1e-8
        assert via_osqp.kkt_residual < 1e-7


def test_auto_routes_constrained_problems_to_osqp_and_native_rejects_them() -> None:
    result = solve(MU4, np.eye(4), risk_aversion=1.0, sector_exposure=SECTORS, sector_upper=[0.4, 0.6], backend="auto")
    assert result.backend == "osqp"
    with pytest.raises(ValueError, match="native backend does not support"):
        solve(MU4, np.eye(4), risk_aversion=1.0, sector_exposure=SECTORS, sector_upper=[0.4, 0.6], backend="native")
    with pytest.raises(ValueError, match="native backend does not support"):
        solve(MU4, np.eye(4), risk_aversion=1.0, turnover_limit=0.3, backend="native")


def test_frontier_respects_constraints() -> None:
    points = trace_frontier(
        MU4, np.eye(4), n_points=6, upper=1.0,
        sector_exposure=SECTORS, sector_upper=[0.4, 0.6],
        turnover_limit=0.9, previous_weights=PREVIOUS,
    )
    assert len(points) == 6
    for point in points:
        assert point.backend == "osqp" and point.converged
        assert np.all(SECTORS @ point.weights <= np.array([0.4, 0.6]) + 1e-8)
        assert np.abs(point.weights - PREVIOUS).sum() <= 0.9 + 1e-8


# -------------------------------------------------------------- validation
def test_infeasible_constraints_raise_value_error() -> None:
    # Sector caps summing to less than the budget cannot be satisfied.
    with pytest.raises(ValueError, match="infeasible constraints"):
        solve(MU4, np.eye(4), risk_aversion=1.0, sector_exposure=SECTORS, sector_upper=[0.3, 0.3])
    # Zero turnover freezes PREVIOUS, which violates the sector cap.
    with pytest.raises(ValueError, match="infeasible constraints"):
        solve(MU4, np.eye(4), risk_aversion=1.0, sector_exposure=SECTORS, sector_upper=[0.4, 0.6],
              turnover_limit=0.0, previous_weights=PREVIOUS)
    # Too little turnover to bring sector A (0.8) down to 0.4.
    with pytest.raises(ValueError, match="infeasible constraints"):
        solve(MU4, np.eye(4), risk_aversion=1.0, sector_exposure=SECTORS, sector_upper=[0.4, 0.6],
              turnover_limit=0.2, previous_weights=PREVIOUS)


def test_invalid_constraint_arguments_raise() -> None:
    mu, cov = MU4, np.eye(4)
    with pytest.raises(ValueError):
        solve(mu, cov, sector_exposure=SECTORS)  # missing cap
    with pytest.raises(ValueError):
        solve(mu, cov, sector_upper=0.5)  # cap without exposure
    with pytest.raises(ValueError):
        solve(mu, cov, sector_exposure=np.ones((2, 3)), sector_upper=0.5)  # wrong n
    with pytest.raises(ValueError):
        solve(mu, cov, sector_exposure=SECTORS, sector_upper=[0.5, 0.5, 0.5])  # wrong k
    with pytest.raises(ValueError):
        solve(mu, cov, sector_exposure=np.array([[np.nan, 0, 0, 0]]), sector_upper=0.5)
    with pytest.raises(ValueError):
        solve(mu, cov, sector_exposure=SECTORS, sector_upper=[0.5, 0.5, 0.5, 0.5])
    with pytest.raises(ValueError):
        solve(mu, cov, turnover_limit=-0.1)
    with pytest.raises(ValueError):
        solve(mu, cov, turnover_limit=np.inf)
    with pytest.raises(ValueError):
        solve(mu, cov, turnover_limit=0.5, previous_weights=[0.5, 0.5])
    with pytest.raises(ValueError):
        solve(mu, cov, turnover_limit=0.5, previous_weights=[0.5, 0.5, 0.5, 0.0])
    with pytest.raises(ValueError):
        solve(mu, cov, turnover_limit=0.5, previous_weights=[np.nan, 0.5, 0.25, 0.25])
    with pytest.raises(ValueError):
        solve(mu, cov, turnover_limit=0.5, backend="numpy")


def test_unknown_and_small_dimension_boundaries() -> None:
    # Single asset: both constraints are trivially satisfied.
    one = solve(np.array([0.1]), np.eye(1), sector_exposure=np.array([[1.0]]), sector_upper=1.0,
                turnover_limit=0.0, previous_weights=[1.0])
    assert np.allclose(one.weights, [1.0]) and one.converged
    # Two assets with shorts allowed under lower bounds.
    mu = np.array([0.2, 0.1])
    cov = np.array([[0.04, 0.0], [0.0, 0.09]])
    result = solve(mu, cov, risk_aversion=1.0, lower=-0.5, upper=1.5,
                   sector_exposure=np.array([[1.0, 0.0]]), sector_upper=0.9,
                   turnover_limit=0.4, previous_weights=[0.5, 0.5])
    assert result.converged and result.kkt_residual < 1e-7
    assert abs(float(result.weights.sum()) - 1.0) < 1e-8
    assert result.weights[0] <= 0.9 + 1e-8
    assert np.abs(result.weights - np.array([0.5, 0.5])).sum() <= 0.4 + 1e-8
    assert np.all(result.weights >= -0.5 - 1e-8) and np.all(result.weights <= 1.5 + 1e-8)
    # n_sectors > n_assets (overlapping exposures) still works.
    exposure = np.vstack([np.eye(2), np.ones((1, 2))])
    result = solve(mu, cov, risk_aversion=1.0, sector_exposure=exposure, sector_upper=[0.9, 0.9, 1.0])
    assert result.converged
    assert np.all(exposure @ result.weights <= np.array([0.9, 0.9, 1.0]) + 1e-8)


def test_api_accepts_and_returns_constrained_solutions() -> None:
    from fastapi.testclient import TestClient

    from optengine.service.app import create_app

    client = TestClient(create_app())
    response = client.post(
        "/v1/optimize",
        json={
            "mu": MU4.tolist(),
            "cov": np.eye(4).tolist(),
            "risk_aversion": 1.0,
            "sector_exposure": SECTORS.tolist(),
            "sector_upper": [0.4, 0.6],
            "turnover_limit": 0.8,
            "previous_weights": PREVIOUS.tolist(),
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    weights = np.asarray(payload["weights"])
    assert payload["backend"] == "osqp" and payload["converged"] is True
    assert np.all(SECTORS @ weights <= np.array([0.4, 0.6]) + 1e-8)
    assert np.abs(weights - PREVIOUS).sum() <= 0.8 + 1e-8

    # Semantic validation failures are 422; infeasible sector caps are 400.
    bad = client.post("/v1/optimize", json={"mu": MU4.tolist(), "cov": np.eye(4).tolist(), "sector_upper": 0.5})
    assert bad.status_code == 422
    bad_shape = client.post("/v1/optimize", json={"mu": MU4.tolist(), "cov": np.eye(4).tolist(),
                                                   "sector_exposure": np.ones((2, 3)).tolist(), "sector_upper": 0.5})
    assert bad_shape.status_code == 422
    infeasible = client.post("/v1/optimize", json={"mu": MU4.tolist(), "cov": np.eye(4).tolist(),
                                                    "sector_exposure": SECTORS.tolist(), "sector_upper": [0.3, 0.3]})
    assert infeasible.status_code == 400

    frontier = client.post("/v1/frontier", json={"mu": MU4.tolist(), "cov": np.eye(4).tolist(), "n_points": 4,
                                                  "sector_exposure": SECTORS.tolist(), "sector_upper": [0.4, 0.6]})
    assert frontier.status_code == 200
    for point in frontier.json()["points"]:
        assert np.all(SECTORS @ np.asarray(point["weights"]) <= np.array([0.4, 0.6]) + 1e-8)
