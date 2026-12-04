# Time-Series Forecaster — Forecast the Future From the Past, From Scratch

**Decomposition, Holt-Winters ETS, ARIMA, rolling-origin backtests and ensembles — pure NumPy, offline, deterministic, no model, no API key.** Point forecasts are easy; knowing which model to trust is the hard part. This package backtests every candidate on your own series at exactly the horizon you ask for, picks the winner by MAPE, and reports the full scoreboard so the choice is auditable.

## Results (measured, not claimed)

Demo: a synthetic 720-day daily sales series with known structure (base 120, trend +0.08/day, weekly seasonality ±18, annual seasonality ±8, noise σ=6, two promo weeks). Run it yourself with `tsforecast demo`.

| Metric | Measured |
|---|---|
| Test suite | **43/43 tests pass**, verified twice — including in a fresh venv installed from `requirements.txt` only |
| Backtest (horizon 30, 4 folds) | seasonal-naive **4.53%** MAPE, Holt-Winters 4.65%, ARIMA 6.34%, naive 11.58% |
| Demo forecast (30 days) | 166.1 → 179.2, mean 177.3 (winner: seasonal-naive) |
| Decomposition | trend strength 0.89, seasonal strength 0.83; seasonal index range ≈ 36 |
| AR(1) recovery | fitted φ within 0.15 of the true 0.80 on synthetic AR(1) data |

The honest finding is in the table, not hidden from it: on this series the simple seasonal-naive baseline **beats** Holt-Winters (4.53% vs 4.65% MAPE) because the weekly pattern is so stable that repeating last week is hard to improve on — Holt-Winters only wins on RMSE (9.18 vs 9.45). That is the point of the scoreboard: the sophisticated model does not always win, and the forecaster says so instead of hiding it. The inverse-MAPE ensemble is available when no single model deserves full trust.

## Features

- **Classical decomposition** — centred moving-average trend, per-phase seasonal indices, residual; additive and multiplicative; trend/seasonal strength scores.
- **Holt-Winters ETS** — additive trend + seasonality with grid-searched α/β/γ minimising in-sample one-step squared error; Holt and SES fall out as special cases.
- **ARIMA(p, d, 0)** — differencing + AR(p) by OLS, order picked by AIC (p 0–4, d 0–1). No MA terms — stated plainly, and the ensemble covers what AR alone misses.
- **Baselines every model must beat** — naive, seasonal-naive, drift, mean.
- **Rolling-origin backtests** — expanding-window folds at your horizon, scored with MAE / RMSE / MAPE / sMAPE / MASE.
- **Inverse-MAPE ensemble** — the model that actually predicted best gets the most weight.
- **Prediction intervals** — from the winner's one-step residual std, widening as √h.
- **CSV in, forecast out** — `tsforecast forecast --csv sales.csv --horizon 30 --period 7`.

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .

# Bundled demo: synthetic 720-day sales -> scoreboard -> 30-day forecast
tsforecast demo

# Your own series (date,value CSV)
tsforecast forecast --csv sales.csv --horizon 30 --period 7 --json

# Backtest every model on your series
tsforecast backtest --csv sales.csv --horizon 30 --folds 4

# Benchmark on the synthetic series
tsforecast benchmark
```

Or run the demo script directly: `python examples/demo.py`.

## How it works

```
series -> decompose (trend + seasonal + residual, strengths)
       -> backtest each candidate (naive, seasonal-naive, drift, mean,
          Holt-Winters, ARIMA) over rolling-origin folds at horizon h
       -> pick the lowest-MAPE model (or the inverse-MAPE ensemble)
       -> forecast h steps with intervals from one-step residuals
```

## Honest limitations

- ARIMA has no MA terms: pure AR(p) + differencing. A series with strong moving-average structure will be under-modelled; the backtest will show it.
- Prediction intervals assume roughly normal one-step residuals and widen as √h, so for strongly seasonal series they are conservative at long horizons (the demo's day-30 interval is wide — that is the method saying it is unsure, not a bug).
- Single seasonality only (one `period`); a series with both weekly and annual seasonality is handled by Holt-Winters through its trend/level, not modelled explicitly.
- The bundled demo series is synthetic. No real-world data is included; bring your own CSV for real forecasts.
- All models are univariate — no exogenous regressors (promotions, holidays, price) yet.
