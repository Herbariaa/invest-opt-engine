from __future__ import annotations

import pytest

from optengine.solver_benchmark import (
    benchmark,
    constraint_violation,
    generate_problems,
    projected_gradient_kkt,
    solve_clarabel,
    solve_osqp,
)


def test_generate_problems_is_deterministic_and_feasible():
    first = generate_problems(5, seed=7)
    second = generate_problems(5, seed=7)
    assert len(first) == 5
    for a, b in zip(first, second):
        assert a.n_assets == b.n_assets
        assert (a.mu == b.mu).all()
        assert (a.cov == b.cov).all()
        assert a.lower.sum() <= 1.0 + 1e-9
        assert a.upper.sum() >= 1.0 - 1e-9


def test_common_metrics():
    problems = generate_problems(1, seed=1)
    p = problems[0]
    from optengine.optimizer import solve_python

    w = solve_python(p.mu, p.cov, risk_aversion=p.risk_aversion, lower=p.lower, upper=p.upper).weights
    assert constraint_violation(w, p.lower, p.upper) < 1e-7
    assert projected_gradient_kkt(w, p) < 1e-6


@pytest.mark.parametrize("solver", ["osqp", "clarabel"])
def test_external_solvers_match_fista(solver):
    pytest.importorskip("scipy")
    if solver == "osqp":
        pytest.importorskip("osqp")
        solve = solve_osqp
    else:
        pytest.importorskip("clarabel")
        solve = solve_clarabel
    problems = generate_problems(4, seed=42)
    for p in problems:
        from optengine.optimizer import objective, solve_python

        reference = solve_python(p.mu, p.cov, risk_aversion=p.risk_aversion, lower=p.lower, upper=p.upper)
        weights, status = solve(p)
        assert status in {"solved", "solved inaccurate", "Solved", "AlmostSolved"}
        assert constraint_violation(weights, p.lower, p.upper) < 1e-5
        assert abs(objective(weights, p.mu, p.cov, p.risk_aversion) - reference.objective) < 1e-4


def test_benchmark_summary_structure():
    pytest.importorskip("osqp")
    pytest.importorskip("clarabel")
    report = benchmark(generate_problems(2, seed=3), repeats=1)
    assert report["config"]["n_problems"] == 2
    for name in ("fista_python", "fista_native", "osqp", "clarabel"):
        entry = report["summary"][name]
        if entry.get("available"):
            assert entry["solved"] == 2
            assert entry["median_ms"] > 0
            assert entry["max_constraint_violation"] < 1e-4
