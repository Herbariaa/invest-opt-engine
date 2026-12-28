"""Benchmark FISTA against OSQP and Clarabel on random box+simplex QPs.

Run with the optional benchmark dependencies::

    pip install -e ".[bench]"
    python -m optengine.solver_benchmark --out results/qp_solver_benchmark.json

The same generated problems are solved by every solver; objective values,
constraint violations, a common projected-gradient KKT residual and median
wall-clock time are recorded.  No result is fabricated when a solver is
missing: missing optional dependencies raise a clear error.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .native import native_available
from .optimizer import objective as qp_objective
from .optimizer import project_box_simplex, solve, solve_python


@dataclass
class Problem:
    n_assets: int
    mu: np.ndarray
    cov: np.ndarray
    risk_aversion: float
    lower: np.ndarray
    upper: np.ndarray


def generate_problems(
    n_problems: int = 60,
    *,
    seed: int = 20261228,
    min_assets: int = 2,
    max_assets: int = 20,
) -> list[Problem]:
    """Deterministic random mean-variance problems with feasible box bounds."""
    rng = np.random.default_rng(seed)
    problems: list[Problem] = []
    for _ in range(n_problems):
        n = int(rng.integers(min_assets, max_assets + 1))
        m = int(rng.integers(5, 30))
        factors = rng.normal(0.0, 0.12, (m, n))
        cov = factors.T @ factors / m + np.diag(rng.uniform(0.005, 0.03, n))
        cov = (cov + cov.T) / 2.0
        mu = rng.normal(0.05, 0.03, n)
        risk_aversion = float(10.0 ** rng.uniform(-1.0, 1.0))
        lower = np.zeros(n, dtype=np.float64)
        upper = np.minimum(1.0, 1.0 / n + rng.uniform(0.05, 0.25, n)).astype(np.float64)
        if float(upper.sum()) < 1.05:
            upper[-1] = min(1.0, float(upper[-1] + (1.05 - float(upper.sum()))))
        problems.append(Problem(n, mu, cov, risk_aversion, lower, upper))
    return problems


def constraint_violation(w: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(
        max(
            abs(float(np.sum(w)) - 1.0),
            float(np.max(np.maximum(lower - w, 0.0))),
            float(np.max(np.maximum(w - upper, 0.0))),
        )
    )


def projected_gradient_kkt(
    w: np.ndarray, problem: Problem, *, max_eig: float | None = None
) -> float:
    """Common KKT measure: projected-gradient mapping residual with step 1/L."""
    if max_eig is None:
        max_eig = float(np.linalg.eigvalsh(problem.cov).max())
    step = 1.0 / max(max_eig, 1e-12)
    gradient = problem.cov @ w - problem.risk_aversion * problem.mu
    projected = project_box_simplex(w - step * gradient, problem.lower, problem.upper)
    return float(np.max(np.abs(w - projected)) / step)


def solve_osqp(problem: Problem) -> tuple[np.ndarray, str]:
    try:
        import osqp
        import scipy.sparse as sp
    except ImportError as exc:  # optional dependency
        raise RuntimeError("OSQP 基准需要 `pip install -e '.[bench]'`（osqp + scipy）") from exc
    n = problem.n_assets
    P = sp.csc_matrix(np.triu(problem.cov))
    q = -problem.risk_aversion * problem.mu
    A = sp.vstack([sp.csc_matrix(np.ones((1, n))), sp.eye(n)], format="csc")
    lower = np.concatenate(([1.0], problem.lower))
    upper = np.concatenate(([1.0], problem.upper))
    solver = osqp.OSQP()
    solver.setup(
        P=P,
        q=q,
        A=A,
        l=lower,
        u=upper,
        verbose=False,
        eps_abs=1e-9,
        eps_rel=1e-9,
        max_iter=20000,
        polish=True,
    )
    result = solver.solve()
    status = str(result.info.status)
    if status not in {"solved", "solved inaccurate"}:
        raise RuntimeError(f"OSQP 未求解成功：{status}")
    return np.asarray(result.x, dtype=np.float64), status


def solve_clarabel(problem: Problem) -> tuple[np.ndarray, str]:
    try:
        import clarabel
        import scipy.sparse as sp
    except ImportError as exc:  # optional dependency
        raise RuntimeError("Clarabel 基准需要 `pip install -e '.[bench]'`（clarabel + scipy）") from exc
    n = problem.n_assets
    P = sp.csc_matrix(np.triu(problem.cov))
    q = -problem.risk_aversion * problem.mu
    A = sp.vstack(
        [
            sp.csc_matrix(np.ones((1, n))),
            sp.eye(n, format="csc"),
            -sp.eye(n, format="csc"),
        ],
        format="csc",
    )
    b = np.concatenate(([1.0], problem.upper, -problem.lower))
    cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(2 * n)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-9
    settings.tol_gap_rel = 1e-9
    settings.tol_feas = 1e-9
    settings.max_iter = 10000
    solver = clarabel.DefaultSolver(P, q, A, b, cones, settings)
    solution = solver.solve()
    status = str(solution.status)
    if status not in {"Solved", "AlmostSolved"}:
        raise RuntimeError(f"Clarabel 未求解成功：{status}")
    return np.asarray(solution.x, dtype=np.float64), status


def _timed_solver(
    name: str, problem: Problem, repeats: int, max_eig: float
) -> dict[str, Any]:
    if name == "fista_python":
        call: Callable[[Problem], np.ndarray] = lambda p: solve_python(
            p.mu, p.cov, risk_aversion=p.risk_aversion, lower=p.lower, upper=p.upper
        ).weights
    elif name == "fista_native":
        if not native_available():
            return {"available": False}
        call = lambda p: solve(
            p.mu, p.cov, risk_aversion=p.risk_aversion, lower=p.lower, upper=p.upper
        ).weights
    elif name == "osqp":
        call = lambda p: solve_osqp(p)[0]
    elif name == "clarabel":
        call = lambda p: solve_clarabel(p)[0]
    else:
        raise ValueError(f"unknown solver: {name}")

    times: list[float] = []
    last_weights: np.ndarray | None = None
    for _ in range(repeats):
        started = time.perf_counter()
        last_weights = call(problem)
        times.append((time.perf_counter() - started) * 1000.0)
    assert last_weights is not None
    return {
        "available": True,
        "median_ms": float(statistics.median(times)),
        "min_ms": float(min(times)),
        "max_ms": float(max(times)),
        "objective": qp_objective(last_weights, problem.mu, problem.cov, problem.risk_aversion),
        "constraint_violation": constraint_violation(last_weights, problem.lower, problem.upper),
        "kkt_residual": projected_gradient_kkt(last_weights, problem, max_eig=max_eig),
        "weights": last_weights,
    }


def benchmark(
    problems: list[Problem] | None = None,
    *,
    repeats: int = 3,
    solvers: tuple[str, ...] = ("fista_python", "fista_native", "osqp", "clarabel"),
) -> dict[str, Any]:
    problems = problems or generate_problems()
    per_solver: dict[str, list[dict[str, Any]]] = {name: [] for name in solvers}
    for index, problem in enumerate(problems):
        max_eig = float(np.linalg.eigvalsh(problem.cov).max())
        for name in solvers:
            result = _timed_solver(name, problem, repeats, max_eig)
            if not result.get("available", True):
                continue
            result["problem_index"] = index
            result["n_assets"] = problem.n_assets
            per_solver[name].append(result)

    summary: dict[str, Any] = {}
    for name, rows in per_solver.items():
        if not rows:
            summary[name] = {"available": False}
            continue
        reference_objectives = [r["objective"] for r in per_solver.get("fista_native", per_solver.get("fista_python", []))]
        diffs = []
        if reference_objectives and len(reference_objectives) == len(rows):
            diffs = [abs(r["objective"] - ref) for r, ref in zip(rows, reference_objectives)]
        summary[name] = {
            "available": True,
            "solved": len(rows),
            "median_ms": float(statistics.median([r["median_ms"] for r in rows])),
            "mean_ms": float(statistics.fmean([r["median_ms"] for r in rows])),
            "p95_ms": float(np.percentile([r["median_ms"] for r in rows], 95)),
            "max_constraint_violation": max(r["constraint_violation"] for r in rows),
            "max_kkt_residual": max(r["kkt_residual"] for r in rows),
            "mean_objective_diff_vs_fista_native": float(statistics.fmean(diffs)) if diffs else None,
            "max_objective_diff_vs_fista_native": max(diffs) if diffs else None,
        }
    return {
        "meta": {
            "benchmark": "invest-opt-engine/qp-solvers",
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "native_available": native_available(),
            "note": "Synthetic random QPs; production/company data is not used.",
        },
        "config": {
            "n_problems": len(problems),
            "seed": 20261228,
            "min_assets": min(p.n_assets for p in problems),
            "max_assets": max(p.n_assets for p in problems),
            "repeats": repeats,
        },
        "summary": summary,
        "per_problem": {
            name: [
                {k: v for k, v in row.items() if k != "weights"}
                for row in rows
            ]
            for name, rows in per_solver.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark FISTA vs OSQP/Clarabel on random QPs")
    parser.add_argument("--problems", type=int, default=60)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--out", default="results/qp_solver_benchmark.json")
    args = parser.parse_args(argv)
    problems = generate_problems(args.problems, seed=args.seed)
    report = benchmark(problems, repeats=args.repeats)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"config": report["config"], "summary": report["summary"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
