import numpy as np
import pytest

from tsforecast.decomposition import decompose
from tsforecast.series import Series, generate_sales


def test_decomposition_recovers_weekly_seasonality():
    series = generate_sales()
    dec = decompose(series)
    # Seasonal index peaks mid-week pattern: range should be ~2*18 = 36.
    assert dec.seasonal_index.max() - dec.seasonal_index.min() == pytest.approx(36, abs=8)
    assert dec.seasonal_strength > 0.5
    assert dec.trend_strength > 0.3


def test_decomposition_additive_reconstructs():
    series = generate_sales()
    dec = decompose(series)
    recon = dec.reconstruct()
    valid = ~np.isnan(recon)
    assert np.allclose(recon[valid], series.values[valid], atol=1e-6)


def test_decomposition_pure_seasonal():
    t = np.arange(140, dtype=float)
    values = 10 + 5 * np.sin(2 * np.pi * t / 7)
    dec = decompose(Series(values, period=7))
    assert dec.seasonal_strength > 0.8
    assert dec.trend_strength < 0.3


def test_decomposition_multiplicative_positive():
    series = generate_sales()
    dec = decompose(series, mode="multiplicative")
    assert np.all(dec.seasonal_index > 0.5)
    assert abs(dec.seasonal_index.mean() - 1.0) < 0.05


def test_decomposition_rejects_bad_mode_and_short():
    with pytest.raises(ValueError):
        decompose(generate_sales(), mode="log")
    with pytest.raises(ValueError):
        decompose(Series(np.arange(10, dtype=float), period=7))
