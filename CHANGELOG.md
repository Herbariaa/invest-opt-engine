# Changelog

## Unreleased

- [ ] Sector exposure and turnover constraints (#1)
- [ ] Vectorize walk-forward backtest and add performance benchmark (#3)

## v0.2.0 — 2026-12-28

### Added

- `optengine/solver_benchmark.py`: same random QP (60 problems, 2–20 assets, seed 20261228) solved by Python FISTA, C++ FISTA, OSQP and Clarabel; common projected-gradient KKT residual, constraint violation, objective diff and wall-clock timing.
- Optional `bench` extra (`osqp`, `clarabel`, `scipy`) and CLI `python -m optengine.solver_benchmark`.
- Raw result `results/qp_solver_benchmark.json` and 5 new tests (28 total).
- On this benchmark: C++ FISTA median 0.325 ms, OSQP 0.395 ms, Clarabel 0.183 ms, Python FISTA 1.451 ms; all objective diffs vs C++ FISTA < 1e-9; OSQP has the smallest KKT residual (3.85e-17).

## v0.1.0 — 2026-12-26

- Initial public release: box + simplex mean-variance QP, exact projection, FISTA with adaptive restart, Python reference and C++17 core via ctypes, covariance shrinkage, frontier trace, walk-forward backtest, FastAPI service, 23 tests.
