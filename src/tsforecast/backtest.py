"""Rolling-origin backtests and ensembles.

Backtest: expanding-window folds — train on everything up to the fold
cut-off, forecast the next ``horizon`` points, score them. The ensemble
weights each model by the inverse of its backtest MAPE, so the model that
actually predicted best gets the most say.
"""

from __future__ import annotations

import numpy as np

from .metrics import all_metrics


def backtest(model_cls, values, period: int = 1, horizon: int = 30,
             folds: int = 4, **kwargs) -> dict:
    """Run rolling-origin backtest for one model class. Returns per-fold
    metrics plus their mean."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n <= folds * horizon + 10:
        raise ValueError("series too short for this backtest")
    fold_metrics = []
    for fold in range(folds):
        cut = n - (folds - fold) * horizon
        train, test = values[:cut], values[cut:cut + horizon]
        model = model_cls(**kwargs).fit(train, period)
        pred = model.predict(horizon)
        fold_metrics.append(all_metrics(test, pred, train, period))
    mean = {k: float(np.mean([f[k] for f in fold_metrics]))
            for k in fold_metrics[0]}
    return {"folds": fold_metrics, "mean": mean}


def compare(models, values, period: int = 1, horizon: int = 30,
            folds: int = 4) -> dict:
    """Backtest every (name, model) pair; returns {name: backtest result}."""
    return {name: backtest(cls, values, period, horizon, folds)
            for name, cls in models}


class Ensemble:
    """Inverse-MAPE weighted combination of fitted models."""

    name = "ensemble"

    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights

    @classmethod
    def from_backtest(cls, fitted_models, backtest_means):
        """Build from fitted models + their backtest mean-MAPE dict."""
        mapes = np.array([max(backtest_means[m.name]["mape"], 1e-9)
                          for m in fitted_models])
        weights = (1.0 / mapes) / np.sum(1.0 / mapes)
        return cls(fitted_models, weights=weights)

    def fit(self, values, period: int = 1):
        for model in self.models:
            model.fit(values, period)
        if self.weights is None:
            self.weights = np.full(len(self.models), 1.0 / len(self.models))
        return self

    def predict(self, h: int):
        preds = np.array([m.predict(h) for m in self.models])
        return np.average(preds, axis=0, weights=self.weights)

    def fitted_values(self):
        fitted = np.array([m.fitted_values() for m in self.models])
        return np.average(fitted, axis=0, weights=self.weights)
