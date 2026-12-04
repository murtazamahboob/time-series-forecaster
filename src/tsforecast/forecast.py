"""The Forecaster facade: backtest every candidate on the series, pick the
best by MAPE, forecast with prediction intervals from the winner's
one-step residuals. The pick and the full scoreboard are part of the
result, so the choice is auditable — never a black box.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .arima import ARIMA
from .backtest import Ensemble, backtest, compare
from .baselines import Drift, Mean, Naive, SeasonalNaive
from .decomposition import decompose
from .ets import HoltWinters
from .metrics import all_metrics
from .series import Series

CANDIDATES = [
    ("naive", Naive),
    ("seasonal-naive", SeasonalNaive),
    ("drift", Drift),
    ("mean", Mean),
    ("holt-winters", HoltWinters),
    ("arima", ARIMA),
]


@dataclass
class ForecastResult:
    forecast: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    horizon: int
    best_model: str
    scoreboard: dict = field(default_factory=dict)
    trend_strength: float = 0.0
    seasonal_strength: float = 0.0
    resid_std: float = 0.0

    def summary(self) -> str:
        lines = [f"Best model: {self.best_model} (backtest MAPE "
                 f"{self.scoreboard[self.best_model]['mean']['mape']:.2f}%)",
                 "Backtest MAPE by model:"]
        for name, result in sorted(self.scoreboard.items(),
                                   key=lambda kv: kv[1]["mean"]["mape"]):
            lines.append(f"  {name:15s} {result['mean']['mape']:6.2f}%  "
                         f"MAE {result['mean']['mae']:.2f}  "
                         f"MASE {result['mean']['mase']:.2f}")
        lines.append(f"Trend strength {self.trend_strength:.2f}, "
                     f"seasonal strength {self.seasonal_strength:.2f}")
        lines.append(f"Forecast (next {self.horizon}): "
                     f"{self.forecast[0]:.1f} -> {self.forecast[-1]:.1f}, "
                     f"mean {self.forecast.mean():.1f}")
        return "\n".join(lines)


class Forecaster:
    """Fit candidates, backtest, forecast with the winner.

    ``horizon`` is the forecast length and the backtest horizon, so the
    scoreboard measures exactly the task being asked for.
    """

    def __init__(self, horizon: int = 30, folds: int = 4):
        self.horizon = horizon
        self.folds = folds

    def fit(self, series: Series) -> ForecastResult:
        values = series.values
        period = series.period
        horizon = min(self.horizon, max(7, len(values) // 8))
        results = compare(CANDIDATES, values, period, horizon, self.folds)
        best_name = min(results, key=lambda n: results[n]["mean"]["mape"])
        best_cls = dict(CANDIDATES)[best_name]
        best = best_cls().fit(values, period)
        forecast = best.predict(self.horizon)
        fitted = best.fitted_values()
        resid = values - fitted
        resid = resid[~np.isnan(resid)]
        resid_std = float(np.std(resid)) if len(resid) else 0.0
        # Intervals widen with the step ahead: sigma * sqrt(step).
        steps = np.sqrt(np.arange(1, self.horizon + 1))
        half = 1.96 * resid_std * steps
        try:
            dec = decompose(series)
            trend_s, seasonal_s = dec.trend_strength, dec.seasonal_strength
        except ValueError:
            trend_s, seasonal_s = 0.0, 0.0
        return ForecastResult(
            forecast=forecast,
            lower=forecast - half,
            upper=forecast + half,
            horizon=self.horizon,
            best_model=best_name,
            scoreboard=results,
            trend_strength=trend_s,
            seasonal_strength=seasonal_s,
            resid_std=resid_std,
        )

    def ensemble_forecast(self, series: Series) -> ForecastResult:
        """Same scoreboard, but the forecast is the inverse-MAPE ensemble
        of all candidates instead of the single winner."""
        values = series.values
        period = series.period
        horizon = min(self.horizon, max(7, len(values) // 8))
        results = compare(CANDIDATES, values, period, horizon, self.folds)
        fitted_models = [cls().fit(values, period) for _, cls in CANDIDATES]
        means = {name: results[name]["mean"] for name, _ in CANDIDATES}
        ensemble = Ensemble.from_backtest(fitted_models, means)
        forecast = ensemble.predict(self.horizon)
        fitted = ensemble.fitted_values()
        resid = values - fitted
        resid_std = float(np.std(resid))
        steps = np.sqrt(np.arange(1, self.horizon + 1))
        half = 1.96 * resid_std * steps
        best_name = min(results, key=lambda n: results[n]["mean"]["mape"])
        return ForecastResult(
            forecast=forecast,
            lower=forecast - half,
            upper=forecast + half,
            horizon=self.horizon,
            best_model=f"ensemble (best single: {best_name})",
            scoreboard=results,
            resid_std=resid_std,
        )
