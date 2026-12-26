from __future__ import annotations

import numpy as np
import pytest

from optengine import native_available, solve

pytestmark = pytest.mark.skipif(
    not native_available(), reason="C++ core not built; run `make` first"
)


def test_native_and_python_agree_on_random_problems() -> None:
    rng = np.random.default_rng(2026)
    worst_difference = 0.0
    for _ in range(25):
        n = int(rng.integers(2, 18))
        k = int(rng.integers(1, 6))
        loadings = rng.normal(size=(n, k))
        cov = loadings @ loadings.T / n + np.eye(n) * rng.uniform(0.01, 0.2)
        mu = rng.normal(0.0, 0.15, n)
        lower = np.zeros(n)
        upper = np.full(n, max(0.5, 1.05 / n))
        lam = float(rng.uniform(0.0, 5.0))
        reference = solve(mu, cov, risk_aversion=lam, lower=lower, upper=upper, backend="python")
        compiled = solve(mu, cov, risk_aversion=lam, lower=lower, upper=upper, backend="native")
        assert compiled.backend == "native"
        assert reference.converged and compiled.converged
        difference = float(np.max(np.abs(reference.weights - compiled.weights)))
        worst_difference = max(worst_difference, difference)
        assert difference < 1e-7, difference
        assert abs(reference.objective - compiled.objective) < 1e-10
    assert worst_difference < 1e-7


def test_auto_backend_prefers_native() -> None:
    result = solve(np.array([0.1, 0.2]), np.eye(2), backend="auto")
    assert result.backend == "native"
    assert result.converged
    assert abs(float(result.weights.sum()) - 1.0) < 1e-9
