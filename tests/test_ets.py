import numpy as np
import pytest

from tsforecast.ets import HoltWinters
from tsforecast.series import generate_sales, generate_trend


def test_holt_winters_finds_trend():
    series = generate_trend(n=120, slope=2.0)
    model = HoltWinters().fit(series.values, period=1)
    pred = model.predict(5)
    # Last value ~50 + 2*119 = 288; trend forecast keeps rising.
    assert pred[0] > series.values[-1]
    assert np.all(np.diff(pred) > 0)
    assert model.trend_ == pytest.approx(2.0, abs=0.5)


def test_holt_winters_seasonal_beats_naive_on_sales():
    from tsforecast.baselines import SeasonalNaive
    from tsforecast.metrics import mape

    series = generate_sales()
    train, test = series.values[:660], series.values[660:]
    hw = HoltWinters().fit(train, period=7)
    sn = SeasonalNaive().fit(train, period=7)
    assert mape(test[:30], hw.predict(30)) < mape(test[:30], sn.predict(30))


def test_holt_winters_grid_params_in_range():
    model = HoltWinters().fit(generate_sales().values, period=7)
    assert 0 < model.alpha <= 1
    assert 0 < model.beta <= 1
    assert 0 < model.gamma <= 1
    assert len(model.predict(30)) == 30
    assert len(model.fitted_values()) == 720


def test_holt_winters_flat_series():
    model = HoltWinters().fit(np.full(50, 7.0), period=1)
    assert np.allclose(model.predict(3), 7.0, atol=0.5)
