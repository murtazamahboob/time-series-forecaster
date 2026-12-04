import numpy as np
import pytest

from tsforecast.arima import ARIMA
from tsforecast.series import generate_ar1, generate_sales, generate_trend


def test_arima_recovers_ar1_phi():
    series = generate_ar1(phi=0.8)
    model = ARIMA().fit(series.values)
    assert model.p_ >= 1
    assert model.coef_[0] == pytest.approx(0.8, abs=0.15)


def test_arima_forecast_decays_toward_mean():
    series = generate_ar1(phi=0.8)
    model = ARIMA().fit(series.values)
    pred = model.predict(10)
    assert len(pred) == 10
    # AR(1) forecasts shrink toward the mean (0) as the horizon grows.
    assert abs(pred[-1]) < abs(pred[0]) + 1e-9 or abs(pred[-1]) < 0.5


def test_arima_handles_trend_with_differencing():
    series = generate_trend(n=120, slope=2.0)
    model = ARIMA().fit(series.values)
    pred = model.predict(5)
    assert pred[0] > series.values[-1]
    assert np.all(np.diff(pred) > 0)


def test_arima_fixed_order():
    model = ARIMA(p=2, d=0).fit(generate_ar1().values)
    assert (model.p_, model.d_) == (2, 0)
    assert len(model.predict(4)) == 4


def test_arima_fitted_values_cover_series():
    series = generate_sales()
    model = ARIMA().fit(series.values)
    fitted = model.fitted_values()
    assert len(fitted) == len(series)
    assert np.all(np.isfinite(fitted))
    # One-step fitted values should track the series closely.
    assert np.mean(np.abs(fitted[10:] - series.values[10:])) < 15
