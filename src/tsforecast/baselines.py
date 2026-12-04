"""Baselines every real model must beat. All share one interface:
``fit(values, period)`` then ``predict(h)`` and ``fitted_values()`` (one-step
in-sample forecasts, used for residual intervals).
"""

from __future__ import annotations

import numpy as np


class BaseModel:
    name = "base"

    def fit(self, values, period: int = 1) -> "BaseModel":
        raise NotImplementedError

    def predict(self, h: int) -> np.ndarray:
        raise NotImplementedError

    def fitted_values(self) -> np.ndarray:
        raise NotImplementedError


class Naive(BaseModel):
    """Tomorrow = today."""

    name = "naive"

    def fit(self, values, period: int = 1):
        self.values_ = np.asarray(values, dtype=float)
        return self

    def predict(self, h: int):
        return np.full(h, self.values_[-1])

    def fitted_values(self):
        return np.concatenate([[self.values_[0]], self.values_[:-1]])


class SeasonalNaive(BaseModel):
    """Tomorrow = same phase last season."""

    name = "seasonal-naive"

    def fit(self, values, period: int = 1):
        self.values_ = np.asarray(values, dtype=float)
        self.period_ = max(1, period)
        return self

    def predict(self, h: int):
        m = self.period_
        out = np.empty(h)
        for i in range(h):
            out[i] = self.values_[len(self.values_) - m + (i % m)] if m > 1 else self.values_[-1]
        # Simpler and correct for m == len edge: index from the tail.
        if m > 1:
            tail = self.values_[-m:]
            out = np.array([tail[i % m] for i in range(h)])
        return out

    def fitted_values(self):
        m = self.period_
        fitted = np.empty(len(self.values_))
        fitted[:m] = self.values_[:m]
        fitted[m:] = self.values_[:-m]
        return fitted


class Drift(BaseModel):
    """Linear trend through first and last point, extended forward."""

    name = "drift"

    def fit(self, values, period: int = 1):
        self.values_ = np.asarray(values, dtype=float)
        n = len(self.values_)
        self.slope_ = (self.values_[-1] - self.values_[0]) / max(n - 1, 1)
        return self

    def predict(self, h: int):
        return self.values_[-1] + self.slope_ * np.arange(1, h + 1)

    def fitted_values(self):
        n = len(self.values_)
        return self.values_[0] + self.slope_ * np.arange(n)


class Mean(BaseModel):
    """Flat forecast at the historical mean."""

    name = "mean"

    def fit(self, values, period: int = 1):
        self.values_ = np.asarray(values, dtype=float)
        self.mean_ = float(np.mean(self.values_))
        return self

    def predict(self, h: int):
        return np.full(h, self.mean_)

    def fitted_values(self):
        return np.full(len(self.values_), self.mean_)
