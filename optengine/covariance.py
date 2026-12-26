"""Covariance estimation utilities (sample covariance + diagonal shrinkage)."""

from __future__ import annotations

import numpy as np


def _as_returns(returns: np.ndarray) -> np.ndarray:
    array = np.asarray(returns, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("returns must be a 2-D array with shape (n_periods, n_assets)")
    if array.shape[0] < 2 or array.shape[1] < 1:
        raise ValueError("returns needs at least two periods and one asset")
    if not np.all(np.isfinite(array)):
        raise ValueError("returns contains NaN or infinite values")
    return array


def sample_covariance(returns: np.ndarray, *, ddof: int = 1) -> np.ndarray:
    """Unbiased sample covariance of asset returns."""
    array = _as_returns(returns)
    if array.shape[0] <= ddof:
        raise ValueError("not enough observations for the requested ddof")
    covariance = np.atleast_2d(np.cov(array, rowvar=False, ddof=ddof))
    return (covariance + covariance.T) / 2.0


def shrink_covariance(
    returns: np.ndarray, *, delta: float | None = None, ddof: int = 1
) -> tuple[np.ndarray, float]:
    """Shrink the sample covariance toward its diagonal.

    The target is ``F = diag(diag(S))`` and the estimator is
    ``(1 - delta) * S + delta * F``.  When ``delta`` is ``None`` it is chosen
    from the data with a Ledoit-Wolf-style criterion: the sampling variance of
    each covariance entry (Gaussian approximation) is compared with its squared
    off-diagonal value, and the ratio is clipped to ``[0, 1]``.

    Returns ``(shrunk_covariance, delta_used)``.
    """
    array = _as_returns(returns)
    n_periods, n_assets = array.shape
    sample = sample_covariance(array, ddof=ddof)
    if n_assets == 1:
        return sample, 0.0
    if delta is None:
        diagonal = np.diag(sample)
        # Under normality: Var(s_ij) ~= (sigma_ii * sigma_jj + sigma_ij^2) / T.
        variance_of_entries = (
            np.outer(diagonal, diagonal) + sample**2
        ) / max(1, n_periods - ddof)
        off_diagonal = ~np.eye(n_assets, dtype=bool)
        numerator = float(variance_of_entries[off_diagonal].sum())
        denominator = float((sample[off_diagonal] ** 2).sum())
        delta_used = 0.0 if denominator <= 0.0 else float(np.clip(numerator / denominator, 0.0, 1.0))
    else:
        delta_used = float(delta)
        if not 0.0 <= delta_used <= 1.0:
            raise ValueError("delta must be in [0, 1]")
    target = np.diag(np.diag(sample))
    shrunk = (1.0 - delta_used) * sample + delta_used * target
    return (shrunk + shrunk.T) / 2.0, delta_used
