# Changelog

## v0.3.0 — 2026-12-29

### Added

- Sector exposure upper bounds `S w <= c` (`sector_exposure`, `sector_upper`) and L1 turnover limit `||w - previous_weights||_1 <= turnover_limit` in `solve` / `trace_frontier`; each constraint is independently optional and off by default (#1).
- `solve_osqp`: OSQP path for the general linearly constrained QP, with the turnover constraint linearised through auxiliary variables `t >= w - previous_weights`, `t >= 0`, `sum(t) <= turnover_limit / 2`; returns the native OSQP KKT residual. `backend="auto"` routes constrained problems to OSQP, `backend="native"` rejects them. `osqp>=1.0` and `scipy>=1.11` are now core dependencies.
- Optional `sector_exposure`, `sector_upper`, `turnover_limit`, `previous_weights` fields on `/v1/optimize` and `/v1/frontier`, and `backend="osqp"`.
- `optengine/backtest.py`: vectorized block kernel `compound_block` and `run_backtest_reference` (the original period-by-period loop, kept for regression parity); `run_backtest` now computes weight drift and portfolio returns for a whole holding block with NumPy and accepts the new constraints (#3).
- `optengine/backtest_benchmark.py` + `results/backtest_benchmark.json`: online reference vs vectorized batch timings for the drift kernel and seven walk-forward configurations, with NAV/return parity checks. Drift kernel 114.1 ms → 18.9 ms (6.04×); end-to-end backtest 1.02–1.12× at every-20-period rebalancing (solver-dominated), 1.90× annual rebalancing, 7.00× buy-and-hold.
- 23 new tests (51 total): constraint feasibility, KKT residual, boundaries, SLSQP oracle comparison, toggle independence, infeasible/invalid inputs, API validation, vectorized-vs-reference backtest parity (including constrained and degenerate-return cases).
- `examples/demo.py`: sector/turnover comparison (none / sector / turnover / both) and constrained backtest; README documents the formulation, KKT residual, limitations and benchmark methodology.

### Changed

- Default `max_iter` for gradient methods and OSQP raised from 5000 to 20000 (API upper limit 200000); API default `max_iter` 20000.
- Version bumped to 0.3.0.

### Known limitations

- General linear constraints only run through OSQP; the C++ core remains budget + box only, and `backend="native"` rejects sector/turnover constraints. Sector support is upper bounds only; turnover is a single total limit, not per-asset or multi-period.
- OSQP may stop at `max_iter` under very tight constraints or ill-conditioned covariance; check `converged`.
- Backtest still re-estimates covariance and solves from scratch at every rebalance (no warm start), so speedups at high rebalancing frequency are modest.


## v0.2.0 — 2026-12-28

### Added

- `optengine/solver_benchmark.py`: same random QP (60 problems, 2–20 assets, seed 20261228) solved by Python FISTA, C++ FISTA, OSQP and Clarabel; common projected-gradient KKT residual, constraint violation, objective diff and wall-clock timing.
- Optional `bench` extra (`osqp`, `clarabel`, `scipy`) and CLI `python -m optengine.solver_benchmark`.
- Raw result `results/qp_solver_benchmark.json` and 5 new tests (28 total).
- On this benchmark: C++ FISTA median 0.325 ms, OSQP 0.395 ms, Clarabel 0.183 ms, Python FISTA 1.451 ms; all objective diffs vs C++ FISTA < 1e-9; OSQP has the smallest KKT residual (3.85e-17).

## v0.1.0 — 2026-12-26

- Initial public release: box + simplex mean-variance QP, exact projection, FISTA with adaptive restart, Python reference and C++17 core via ctypes, covariance shrinkage, frontier trace, walk-forward backtest, FastAPI service, 23 tests.
