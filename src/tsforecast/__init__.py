"""Time-series forecasting from scratch: decomposition, Holt-Winters ETS,
ARIMA, baselines, rolling-origin backtests and ensembles.

Pure NumPy + standard library. Offline, deterministic, no model, no API key.
"""

from .series import Series, generate_sales, load_csv, save_csv
from .forecast import Forecaster, ForecastResult

__all__ = [
    "Series",
    "generate_sales",
    "load_csv",
    "save_csv",
    "Forecaster",
    "ForecastResult",
]

__version__ = "1.0.0"
