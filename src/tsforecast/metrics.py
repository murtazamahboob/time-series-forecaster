"""Forecast accuracy metrics. All take (actual, predicted) arrays of equal
length and return a float. MASE scales by the in-sample naive error, so
MASE < 1 means "better than the naive one-step forecast".
"""

from __future__ import annotations

import numpy as np


def _check(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if a.shape != p.shape:
        raise ValueError("actual and predicted must have the same shape")
    if len(a) == 0:
        raise ValueError("empty input")
    return a, p


def mae(actual, predicted) -> float:
    a, p = _check(actual, predicted)
    return float(np.mean(np.abs(a - p)))


def rmse(actual, predicted) -> float:
    a, p = _check(actual, predicted)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mape(actual, predicted) -> float:
    """Mean absolute percentage error, in percent. Actual values must be
    non-zero."""
    a, p = _check(actual, predicted)
    if np.any(a == 0):
        raise ValueError("MAPE undefined when an actual value is zero")
    return float(np.mean(np.abs((a - p) / a)) * 100.0)


def smape(actual, predicted) -> float:
    """Symmetric MAPE, in percent, 0..200."""
    a, p = _check(actual, predicted)
    denom = (np.abs(a) + np.abs(p)) / 2.0
    if np.any(denom == 0):
        raise ValueError("sMAPE undefined when actual and predicted are both zero")
    return float(np.mean(np.abs(a - p) / denom) * 100.0)


def mase(actual, predicted, train, period: int = 1) -> float:
    """Mean absolute scaled error. ``train`` is the in-sample series the
    naive one-step forecast is computed on."""
    a, p = _check(actual, predicted)
    t = np.asarray(train, dtype=float)
    if len(t) <= period:
        raise ValueError("training series too short for the naive scale")
    naive_errors = np.abs(t[period:] - t[:-period])
    scale = float(np.mean(naive_errors))
    if scale == 0:
        raise ValueError("naive scale is zero (constant training series)")
    return float(np.mean(np.abs(a - p)) / scale)


def all_metrics(actual, predicted, train=None, period: int = 1) -> dict:
    out = {
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mape": mape(actual, predicted),
        "smape": smape(actual, predicted),
    }
    if train is not None:
        out["mase"] = mase(actual, predicted, train, period)
    return out
