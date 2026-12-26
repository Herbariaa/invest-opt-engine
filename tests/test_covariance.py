from __future__ import annotations

import numpy as np
import pytest

from optengine import sample_covariance, shrink_covariance


def test_sample_covariance_matches_numpy() -> None:
    rng = np.random.default_rng(1)
    returns = rng.normal(size=(50, 4))
    assert np.allclose(sample_covariance(returns), np.cov(returns, rowvar=False))


def test_shrinkage_endpoints_and_diagonal_target() -> None:
    rng = np.random.default_rng(2)
    returns = rng.normal(size=(80, 5))
    sample = sample_covariance(returns)
    no_shrink, delta0 = shrink_covariance(returns, delta=0.0)
    full_shrink, delta1 = shrink_covariance(returns, delta=1.0)
    assert delta0 == 0.0 and delta1 == 1.0
    assert np.allclose(no_shrink, sample)
    assert np.allclose(full_shrink, np.diag(np.diag(sample)))
    assert np.allclose(np.diag(full_shrink), np.diag(sample))


def test_auto_shrinkage_is_bounded_and_psd() -> None:
    rng = np.random.default_rng(3)
    returns = rng.normal(size=(20, 8))  # few observations -> more shrinkage
    shrunk, delta = shrink_covariance(returns)
    assert 0.0 <= delta <= 1.0
    assert np.allclose(shrunk, shrunk.T)
    assert np.min(np.linalg.eigvalsh(shrunk)) >= -1e-10
    # Shrinkage should improve conditioning for this short sample.
    sample = sample_covariance(returns)
    assert np.linalg.cond(shrunk) <= np.linalg.cond(sample) + 1e-9


def test_invalid_shrinkage_and_returns_raise() -> None:
    returns = np.random.default_rng(4).normal(size=(10, 3))
    with pytest.raises(ValueError):
        shrink_covariance(returns, delta=1.5)
    with pytest.raises(ValueError):
        sample_covariance(np.ones((1, 3)))
    with pytest.raises(ValueError):
        sample_covariance(np.array([[1.0, np.nan], [2.0, 3.0]]))
