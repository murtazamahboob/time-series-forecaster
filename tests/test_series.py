import numpy as np
import pytest

from tsforecast.series import Series, generate_ar1, generate_sales, generate_trend


def test_series_rejects_nan_and_short():
    with pytest.raises(ValueError):
        Series([1, 2, np.nan, 4])
    with pytest.raises(ValueError):
        Series([1, 2, 3])


def test_generate_sales_structure():
    series = generate_sales()
    assert len(series) == 720
    assert series.period == 7
    assert series.values.min() > 0
    # Deterministic: same seed, same values.
    assert np.array_equal(series.values, generate_sales().values)
    # Trend is visible: second half higher than first half on average.
    assert series.values[360:].mean() > series.values[:360].mean()


def test_generate_sales_weekly_pattern():
    # Weekly seasonality: average by weekday should vary by more than noise.
    series = generate_sales()
    weekday_means = [series.values[i::7].mean() for i in range(7)]
    assert max(weekday_means) - min(weekday_means) > 10


def test_generate_ar1_positive_autocorrelation():
    series = generate_ar1()
    x, y = series.values[:-1], series.values[1:]
    corr = np.corrcoef(x, y)[0, 1]
    assert corr > 0.6  # phi = 0.8


def test_generate_trend_slope():
    series = generate_trend()
    slope = np.polyfit(np.arange(len(series)), series.values, 1)[0]
    assert slope == pytest.approx(2.0, abs=0.05)
