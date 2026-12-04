"""Holt-Winters exponential smoothing (additive trend + additive seasonality),
plus SES and Holt as special cases. Parameters are chosen by a small grid
search minimising in-sample one-step squared error.
"""

from __future__ import annotations

import numpy as np

_GRID = (0.1, 0.3, 0.5, 0.7, 0.9)


def _smooth(values: np.ndarray, period: int, alpha: float, beta: float,
            gamma: float):
    """One Holt-Winters pass. Returns (level, trend, seasonal, one-step fitted)."""
    n = len(values)
    m = period if period and period > 1 else 0
    if m:
        level = float(np.mean(values[:m]))
        trend = float((np.mean(values[m:2 * m]) - np.mean(values[:m])) / m) if n >= 2 * m else 0.0
        seasonal = np.array([values[i] - level for i in range(m)])
    else:
        level = float(values[0])
        trend = float(values[1] - values[0]) if n > 1 else 0.0
        seasonal = np.zeros(0)
    fitted = np.empty(n)
    fitted[0] = values[0]
    for t in range(n):
        if t == 0:
            fitted[t] = level
            continue
        prev_level, prev_trend = level, trend
        season = seasonal[(t - m) % m] if m else 0.0
        fitted[t] = prev_level + prev_trend + season
        level = alpha * (values[t] - season) + (1 - alpha) * (prev_level + prev_trend)
        trend = beta * (level - prev_level) + (1 - beta) * prev_trend
        if m:
            seasonal[t % m] = gamma * (values[t] - level) + (1 - gamma) * season
    return level, trend, seasonal, fitted


class HoltWinters:
    """Additive Holt-Winters. ``period=1`` means Holt (trend, no seasonality);
    ``beta=0`` fixed gives SES — both are reached by the grid search."""

    name = "holt-winters"

    def __init__(self, alpha=None, beta=None, gamma=None):
        self.alpha, self.beta, self.gamma = alpha, beta, gamma

    def fit(self, values, period: int = 1):
        values = np.asarray(values, dtype=float)
        self.values_ = values
        self.period_ = max(1, period)
        m = self.period_ if self.period_ > 1 else 0
        best = None
        for alpha in _GRID:
            for beta in _GRID:
                gammas = _GRID if m else (0.0,)
                for gamma in gammas:
                    _, _, _, fitted = _smooth(values, self.period_, alpha, beta, gamma)
                    # Skip the warm-up (first season) in the score.
                    start = m if m else 1
                    sse = float(np.sum((values[start:] - fitted[start:]) ** 2))
                    if best is None or sse < best[0]:
                        best = (sse, alpha, beta, gamma)
        _, alpha, beta, gamma = best
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        level, trend, seasonal, fitted = _smooth(values, self.period_, alpha, beta, gamma)
        self.level_, self.trend_, self.seasonal_ = level, trend, seasonal
        self.fitted_ = fitted
        self.sse_ = float(np.sum((values - fitted) ** 2))
        return self

    def predict(self, h: int):
        m = self.period_ if self.period_ > 1 else 0
        n = len(self.values_)
        out = np.empty(h)
        for i in range(1, h + 1):
            season = self.seasonal_[(n + i - 1) % m] if m else 0.0
            out[i - 1] = self.level_ + i * self.trend_ + season
        return out

    def fitted_values(self):
        return self.fitted_
