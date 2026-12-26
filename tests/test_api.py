from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from optengine.service.app import create_app

MU = [0.08, 0.12, 0.16]
COV = [[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]]


def _client() -> TestClient:
    return TestClient(create_app())


def test_healthz_reports_native_flag() -> None:
    response = _client().get("/healthz")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert set(payload) == {"status", "version", "native_available"}


def test_optimize_endpoint_returns_feasible_solution() -> None:
    response = _client().post(
        "/v1/optimize",
        json={"mu": MU, "cov": COV, "risk_aversion": 2.0, "lower": 0.0, "upper": 0.7},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["converged"] is True
    weights = payload["weights"]
    assert len(weights) == 3
    assert abs(sum(weights) - 1.0) < 1e-7
    assert all(0.0 - 1e-9 <= w <= 0.7 + 1e-9 for w in weights)
    assert payload["expected_return"] == pytest.approx(sum(w * m for w, m in zip(weights, MU)))
    assert payload["volatility"] > 0


def test_frontier_endpoint() -> None:
    response = _client().post(
        "/v1/frontier",
        json={"mu": MU, "cov": COV, "n_points": 5, "upper": 0.7},
    )
    assert response.status_code == 200
    points = response.json()["points"]
    assert len(points) == 5
    volatilities = [p["volatility"] for p in points]
    assert all(a <= b + 1e-7 for a, b in zip(volatilities, volatilities[1:]))


def test_invalid_requests_are_rejected() -> None:
    client = _client()
    assert client.post("/v1/optimize", json={"mu": MU, "cov": [[1.0, 0.0], [0.0, 1.0]]}).status_code == 422
    assert client.post("/v1/optimize", json={"mu": MU, "cov": COV, "risk_aversion": -1}).status_code == 422
    assert client.post("/v1/optimize", json={"mu": MU, "cov": COV, "backend": "numpy"}).status_code == 422
    # Infeasible bounds pass schema validation and are rejected by the solver.
    infeasible = client.post("/v1/optimize", json={"mu": MU, "cov": COV, "lower": 0.6, "upper": 0.9})
    assert infeasible.status_code == 400
    asymmetric = client.post("/v1/optimize", json={"mu": MU, "cov": [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]})
    assert asymmetric.status_code == 422

