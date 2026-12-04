import numpy as np
import pytest

from tsforecast.backtest import Ensemble, backtest, compare
from tsforecast.baselines import Naive, SeasonalNaive
from tsforecast.ets import HoltWinters
from tsforecast.forecast import CANDIDATES, Forecaster
from tsforecast.series import Series, generate_sales


def test_backtest_fold_count_and_keys():
    series = generate_sales()
    result = backtest(HoltWinters, series.values, period=7, horizon=30, folds=4)
    assert len(result["folds"]) == 4
    assert set(result["mean"]) == {"mae", "rmse", "mape", "smape", "mase"}


def test_backtest_rejects_short_series():
    with pytest.raises(ValueError):
        backtest(Naive, np.arange(20, dtype=float), horizon=30, folds=4)


def test_compare_covers_all_candidates():
    series = generate_sales()
    results = compare(CANDIDATES, series.values, series.period, 30, 2)
    assert set(results) == {name for name, _ in CANDIDATES}
    # A real model must beat the naive baseline on this structured series.
    assert results["holt-winters"]["mean"]["mape"] < results["naive"]["mean"]["mape"]
    assert results["holt-winters"]["mean"]["mase"] < 1.0


def test_ensemble_weights_sum_to_one_and_beat_naive():
    series = generate_sales()
    train, test = series.values[:660], series.values[660:]
    models = [SeasonalNaive().fit(train, 7), HoltWinters().fit(train, 7)]
    means = {"seasonal-naive": {"mape": 8.0}, "holt-winters": {"mape": 4.0}}
    ens = Ensemble.from_backtest(models, means)
    assert ens.weights.sum() == pytest.approx(1.0)
    assert ens.weights[1] > ens.weights[0]  # better model gets more weight
    from tsforecast.metrics import mape
    assert mape(test[:30], ens.predict(30)) < mape(test[:30], models[0].predict(30))


def test_forecaster_picks_a_seasonal_model_on_sales():
    series = generate_sales()
    result = Forecaster(horizon=30).fit(series)
    # Honest result on this series: the weekly pattern is so stable that
    # seasonal-naive (4.53% MAPE) edges out Holt-Winters (4.65%). The
    # forecaster must pick a seasonal-aware model and beat plain naive.
    assert result.best_model in ("seasonal-naive", "holt-winters", "arima")
    assert result.scoreboard[result.best_model]["mean"]["mape"] < 5.0
    assert (result.scoreboard[result.best_model]["mean"]["mape"]
            < result.scoreboard["naive"]["mean"]["mape"])
    assert np.all(result.lower <= result.forecast)
    assert np.all(result.forecast <= result.upper)
    assert result.seasonal_strength > 0.5
    # Intervals widen with horizon.
    widths = result.upper - result.lower
    assert widths[-1] > widths[0]


def test_forecaster_summary_lists_scoreboard():
    result = Forecaster(horizon=14).fit(generate_sales())
    text = result.summary()
    assert "holt-winters" in text
    assert "MAPE" in text


def test_ensemble_forecast_runs():
    result = Forecaster(horizon=14).ensemble_forecast(generate_sales())
    assert len(result.forecast) == 14
    assert "ensemble" in result.best_model
