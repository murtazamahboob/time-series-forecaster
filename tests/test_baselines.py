import numpy as np
import pytest

from tsforecast.baselines import Drift, Mean, Naive, SeasonalNaive


def test_naive_repeats_last():
    model = Naive().fit([1, 2, 3, 10])
    assert list(model.predict(3)) == [10, 10, 10]


def test_seasonal_naive_repeats_last_season():
    model = SeasonalNaive().fit([1, 2, 3, 4, 5, 6], period=3)
    assert list(model.predict(4)) == [4, 5, 6, 4]


def test_drift_extends_slope():
    model = Drift().fit([0, 2, 4, 6])
    assert list(model.predict(2)) == pytest.approx([8, 10])


def test_mean_flat():
    model = Mean().fit([1, 2, 3, 4])
    assert list(model.predict(2)) == pytest.approx([2.5, 2.5])


def test_fitted_values_shapes():
    values = np.arange(20, dtype=float)
    for cls in (Naive, SeasonalNaive, Drift, Mean):
        fitted = cls().fit(values, 4).fitted_values()
        assert len(fitted) == 20
        assert np.all(np.isfinite(fitted))
