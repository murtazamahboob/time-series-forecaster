"""ARIMA(p, d, 0): differencing + AR(p) estimated by OLS on lagged values.
Order (p, d) is picked by AIC over a small grid (d in 0..1, p in 0..4).
MA terms are deliberately not included — the README says so, and the
ensemble covers what AR alone misses. Forecasting recurses on the
differenced scale and then undoes the differencing.
"""

from __future__ import annotations

import numpy as np


def _diff_history(values: np.ndarray, d: int) -> list[np.ndarray]:
    """history[k] is the series after k differences; history[0] is original."""
    history = [np.asarray(values, dtype=float)]
    for _ in range(d):
        history.append(np.diff(history[-1]))
    return history


class ARIMA:
    """ARIMA(p, d, 0) with AIC order selection."""

    name = "arima"

    def __init__(self, p: int | None = None, d: int | None = None,
                 max_p: int = 4, max_d: int = 1):
        self.p, self.d = p, d
        self.max_p, self.max_d = max_p, max_d

    @staticmethod
    def _fit_ar(diffed: np.ndarray, p: int):
        """OLS of y_t on its p lags + intercept. Returns (coef, intercept, sse,
        one-step fitted array with NaN for the first p points)."""
        n = len(diffed)
        fitted = np.full(n, np.nan)
        if p == 0:
            intercept = float(np.mean(diffed))
            fitted[:] = intercept
            return np.zeros(0), intercept, float(np.sum((diffed - intercept) ** 2)), fitted
        if n <= p + 2:
            raise ValueError("series too short for AR order")
        y = diffed[p:]
        X = np.column_stack([np.ones(len(y))] +
                            [diffed[p - k - 1:n - k - 1] for k in range(p)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        fitted[p:] = X @ coef
        resid = y - X @ coef
        return coef[1:], float(coef[0]), float(np.sum(resid ** 2)), fitted

    def fit(self, values, period: int = 1):
        values = np.asarray(values, dtype=float)
        self.values_ = values
        if self.p is not None and self.d is not None:
            candidates = [(self.p, self.d)]
        else:
            candidates = [(p, d) for d in range(self.max_d + 1)
                          for p in range(self.max_p + 1)]
        best = None
        for p, d in candidates:
            try:
                diffed = _diff_history(values, d)[-1]
                if len(diffed) <= p + 2:
                    continue
                _, _, sse, _ = self._fit_ar(diffed, p)
                n_eff = len(diffed) - p
                aic = n_eff * np.log(max(sse, 1e-12) / n_eff) + 2 * (p + 1)
                if best is None or aic < best[0]:
                    best = (aic, p, d)
            except (ValueError, np.linalg.LinAlgError):
                continue
        if best is None:
            raise ValueError("no ARIMA order could be fitted")
        _, p, d = best
        self.p_, self.d_ = p, d
        history = _diff_history(values, d)
        self.history_ = history
        diffed = history[-1]
        coef, intercept, _, fitted_diff = self._fit_ar(diffed, p)
        self.coef_, self.intercept_ = coef, intercept
        self.fitted_diff_ = fitted_diff
        resid = diffed[p:] - fitted_diff[p:]
        self.resid_std_ = float(np.std(resid)) if len(resid) else 0.0
        return self

    def predict(self, h: int):
        p, d = self.p_, self.d_
        diffed = list(self.history_[-1])
        forecasts_diff = []
        for _ in range(h):
            if p == 0:
                nxt = self.intercept_
            else:
                lags = np.array(diffed[-p:][::-1])
                nxt = self.intercept_ + float(np.sum(self.coef_ * lags))
            forecasts_diff.append(nxt)
            diffed.append(nxt)
        forecast = np.array(forecasts_diff)
        # Undo d differences, one level at a time, anchoring on the last
        # observed value of the series one level up.
        for level in range(d, 0, -1):
            anchor = self.history_[level - 1][-1]
            integrated = np.empty_like(forecast)
            running = anchor
            for i, delta in enumerate(forecast):
                running = running + delta
                integrated[i] = running
            forecast = integrated
        return forecast

    def fitted_values(self):
        """One-step in-sample forecasts on the original scale."""
        p, d = self.p_, self.d_
        fitted = self.values_.copy()
        if d == 0:
            fitted[p:] = self.fitted_diff_[p:]
            return fitted
        if d == 1:
            # diffed[i] = y[i+1] - y[i]; fitted y[i+1] = y[i] + fitted_diff[i].
            fitted[1:] = self.values_[:-1] + np.nan_to_num(self.fitted_diff_, nan=0.0)
            return fitted
        return fitted
