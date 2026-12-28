"""FastAPI service for the portfolio optimization engine."""

from __future__ import annotations

from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

from .. import __version__
from ..native import native_available
from ..optimizer import OptimizationResult, solve, trace_frontier

Backend = Literal["auto", "python", "native", "osqp"]


class _Problem(BaseModel):
    mu: list[float] = Field(min_length=1, description="Expected returns per asset")
    cov: list[list[float]] = Field(description="Square covariance matrix")
    lower: float | list[float] = 0.0
    upper: float | list[float] = 1.0
    sector_exposure: list[list[float]] | None = Field(
        default=None, description="Sector loading matrix S with shape (n_sectors, n_assets); S @ w <= sector_upper"
    )
    sector_upper: float | list[float] | None = Field(
        default=None, description="Upper bound per sector exposure (scalar or one per sector)"
    )
    turnover_limit: float | None = Field(
        default=None, ge=0.0, description="L1 turnover limit ||w - previous_weights||_1 <= turnover_limit"
    )
    previous_weights: list[float] | None = Field(
        default=None, description="Previous portfolio weights for the turnover limit (default: equal weights)"
    )
    backend: Backend = "auto"

    @field_validator("mu")
    @classmethod
    def _finite_mu(cls, value: list[float]) -> list[float]:
        if not all(np.isfinite(value)):
            raise ValueError("mu must contain finite numbers")
        return value

    @model_validator(mode="after")
    def _check_shapes(self) -> "_Problem":
        n = len(self.mu)
        if len(self.cov) != n or any(len(row) != n for row in self.cov):
            raise ValueError(f"cov must be a {n}x{n} matrix")
        matrix = np.asarray(self.cov, dtype=np.float64)
        if not np.all(np.isfinite(matrix)):
            raise ValueError("cov must contain finite numbers")
        if np.max(np.abs(matrix - matrix.T)) > 1e-6 * max(1.0, float(np.max(np.abs(matrix)))):
            raise ValueError("cov must be symmetric")
        if self.sector_exposure is not None:
            exposure = np.asarray(self.sector_exposure, dtype=np.float64)
            if exposure.ndim != 2 or exposure.shape[0] == 0 or exposure.shape[1] != n:
                raise ValueError(f"sector_exposure must be a {n}-column matrix with at least one row")
            if not np.all(np.isfinite(exposure)):
                raise ValueError("sector_exposure must contain finite numbers")
            if self.sector_upper is None:
                raise ValueError("sector_upper is required when sector_exposure is provided")
            upper = np.asarray(self.sector_upper, dtype=np.float64).reshape(-1)
            if upper.size not in {1, exposure.shape[0]} or not np.all(np.isfinite(upper)):
                raise ValueError("sector_upper must be a finite scalar or have one entry per sector")
        elif self.sector_upper is not None:
            raise ValueError("sector_upper requires sector_exposure")
        if self.previous_weights is not None and len(self.previous_weights) != n:
            raise ValueError(f"previous_weights must have length {n}")
        return self


class OptimizeRequest(_Problem):
    risk_aversion: float = Field(default=1.0, ge=0.0)
    max_iter: int = Field(default=20000, ge=1, le=200000)
    tol: float = Field(default=1e-9, gt=0.0, le=1e-3)


class OptimizeResponse(BaseModel):
    weights: list[float]
    objective: float
    expected_return: float
    volatility: float
    sharpe: float | None
    risk_aversion: float
    iterations: int
    converged: bool
    backend: str
    kkt_residual: float
    message: str


class FrontierRequest(_Problem):
    n_points: int = Field(default=10, ge=2, le=50)
    risk_aversions: list[float] | None = None


class FrontierResponse(BaseModel):
    points: list[OptimizeResponse]


def _to_response(result: OptimizationResult) -> OptimizeResponse:
    return OptimizeResponse(
        weights=[float(x) for x in result.weights],
        objective=result.objective,
        expected_return=result.expected_return,
        volatility=result.volatility,
        sharpe=result.sharpe,
        risk_aversion=result.risk_aversion,
        iterations=result.iterations,
        converged=result.converged,
        backend=result.backend,
        kkt_residual=result.kkt_residual,
        message=result.message,
    )


def create_app() -> FastAPI:
    app = FastAPI(
        title="invest-opt-engine",
        version=__version__,
        description="Constrained mean-variance optimization with Python/C++ backends.",
    )

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        return {"status": "ok", "version": __version__, "native_available": native_available()}

    @app.post("/v1/optimize", response_model=OptimizeResponse)
    def optimize(request: OptimizeRequest) -> OptimizeResponse:
        try:
            result = solve(
                np.asarray(request.mu),
                np.asarray(request.cov),
                risk_aversion=request.risk_aversion,
                lower=request.lower,
                upper=request.upper,
                sector_exposure=request.sector_exposure,
                sector_upper=request.sector_upper,
                turnover_limit=request.turnover_limit,
                previous_weights=request.previous_weights,
                backend=request.backend,
                max_iter=request.max_iter,
                tol=request.tol,
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _to_response(result)

    @app.post("/v1/frontier", response_model=FrontierResponse)
    def frontier(request: FrontierRequest) -> FrontierResponse:
        try:
            points = trace_frontier(
                np.asarray(request.mu),
                np.asarray(request.cov),
                risk_aversions=request.risk_aversions,
                n_points=request.n_points,
                lower=request.lower,
                upper=request.upper,
                sector_exposure=request.sector_exposure,
                sector_upper=request.sector_upper,
                turnover_limit=request.turnover_limit,
                previous_weights=request.previous_weights,
                backend=request.backend,
            )
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return FrontierResponse(points=[_to_response(point) for point in points])

    return app


app = create_app()
