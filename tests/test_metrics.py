import numpy as np
import pytest

from tsforecast.metrics import all_metrics, mae, mape, mase, rmse, smape


def test_mae_rmse_exact():
    assert mae([1, 2, 3], [1, 2, 4]) == pytest.approx(1 / 3)
    assert rmse([0, 0], [3, 4]) == pytest.approx(3.5355339)


def test_mape_percent():
    assert mape([100, 200], [110, 180]) == pytest.approx(10.0)


def test_smape_bounds():
    assert smape([100], [100]) == pytest.approx(0.0)
    assert 0 <= smape([100, 50], [0, 150]) <= 200


def test_mase_beats_naive_on_smooth_series():
    train = np.arange(100, dtype=float)
    assert mase([100, 101], [100, 101], train) == pytest.approx(0.0)
    assert mase([100, 101], [110, 111], train) == pytest.approx(10.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        mae([1, 2], [1])


def test_mape_zero_actual_raises():
    with pytest.raises(ValueError):
        mape([0, 1], [1, 1])


def test_all_metrics_keys():
    out = all_metrics([100, 110], [100.5, 109.5], train=np.arange(50, 150, dtype=float))
    assert set(out) == {"mae", "rmse", "mape", "smape", "mase"}
    assert out["mase"] == pytest.approx(0.5)  # MAE 0.5 vs naive scale 1.0
