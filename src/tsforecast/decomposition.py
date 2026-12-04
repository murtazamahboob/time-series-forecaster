"""Classical decomposition: trend via centred moving average, seasonal
indices per phase, residual = what is left. Both additive and
multiplicative forms. Also reports trend/seasonal strength (variance
explained), which the forecaster uses to explain its pick.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .series import Series


@dataclass
class Decomposition:
    trend: np.ndarray
    seasonal: np.ndarray
    residual: np.ndarray
    seasonal_index: np.ndarray
    period: int
    mode: str
    trend_strength: float
    seasonal_strength: float

    def reconstruct(self) -> np.ndarray:
        if self.mode == "additive":
            return self.trend + self.seasonal + self.residual
        return self.trend * self.seasonal * self.residual


def _centred_ma(values: np.ndarray, period: int) -> np.ndarray:
    """Centred moving average; NaN where the window does not fit."""
    n = len(values)
    out = np.full(n, np.nan)
    if period == 1:
        return values.astype(float).copy()
    if period % 2 == 1:
        half = period // 2
        kernel = np.ones(period) / period
        conv = np.convolve(values, kernel, mode="valid")
        out[half:half + len(conv)] = conv
    else:
        # Even period: average of two adjacent odd windows.
        half = period // 2
        kernel = np.ones(period) / period
        conv = np.convolve(values, kernel, mode="valid")
        centred = (conv[:-1] + conv[1:]) / 2.0
        out[half:half + len(centred)] = centred
    return out


def decompose(series: Series, mode: str = "additive") -> Decomposition:
    if mode not in ("additive", "multiplicative"):
        raise ValueError("mode must be 'additive' or 'multiplicative'")
    values = series.values
    period = series.period
    if mode == "multiplicative" and np.any(values <= 0):
        raise ValueError("multiplicative decomposition needs positive values")
    if len(values) < 2 * period + 2:
        raise ValueError("series too short to decompose for this period")

    trend = _centred_ma(values, period)
    if mode == "additive":
        detrended = values - trend
    else:
        detrended = values / trend

    # Seasonal index: mean detrended value per phase, centred.
    index = np.zeros(period)
    counts = np.zeros(period)
    for i, value in enumerate(detrended):
        if not np.isnan(value):
            index[i % period] += value
            counts[i % period] += 1
    index = index / np.maximum(counts, 1)
    if mode == "additive":
        index -= index.mean()
    else:
        index /= index.mean()
    seasonal = np.array([index[i % period] for i in range(len(values))])

    if mode == "additive":
        residual = values - trend - seasonal
    else:
        residual = values / (trend * seasonal)

    # Strength: 1 - Var(residual) / Var(series with the other component
    # removed). Seasonal strength uses the detrended series (y - trend);
    # trend strength uses the deseasonalised series (y - seasonal).
    # A zero denominator means the other component removed all variation,
    # so there is nothing for this component to explain: strength 0.
    valid = ~np.isnan(trend) & ~np.isnan(residual)
    if mode == "additive":
        detrended_series = values - trend
        deseason = values - seasonal
    else:
        detrended_series = values / trend
        deseason = values / seasonal
    var_res = float(np.var(residual[valid])) if valid.sum() > 1 else 0.0
    var_detrended = float(np.var(detrended_series[valid])) if valid.sum() > 1 else 0.0
    var_deseason = float(np.var(deseason[valid])) if valid.sum() > 1 else 0.0
    seasonal_strength = float(max(0.0, 1.0 - var_res / var_detrended)) if var_detrended > 0 else 0.0
    trend_strength = float(max(0.0, 1.0 - var_res / var_deseason)) if var_deseason > 0 else 0.0

    return Decomposition(
        trend=trend,
        seasonal=seasonal,
        residual=residual,
        seasonal_index=index,
        period=period,
        mode=mode,
        trend_strength=trend_strength,
        seasonal_strength=seasonal_strength,
    )
