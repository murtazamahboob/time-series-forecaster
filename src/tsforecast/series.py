"""Series container, synthetic series generation and CSV I/O.

A Series is just values + a seasonal period + a name. The synthetic
generator builds a series with a known structure (trend + weekly and annual
seasonality + noise + optional promo spikes) so the demo and the tests have
ground truth to check against. No real-world data is bundled.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Series:
    """One univariate time series."""

    values: np.ndarray
    period: int = 1
    name: str = "series"
    dates: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=float)
        if self.values.ndim != 1:
            raise ValueError("values must be one-dimensional")
        if len(self.values) < 4:
            raise ValueError("need at least 4 observations")
        if self.period < 1:
            raise ValueError("period must be >= 1")
        if np.isnan(self.values).any():
            raise ValueError("values must not contain NaN")

    def __len__(self) -> int:
        return len(self.values)

    def head(self, n: int) -> "Series":
        return Series(self.values[:n], self.period, self.name,
                      self.dates[:n] if self.dates else [])

    def tail(self, n: int) -> "Series":
        return Series(self.values[-n:], self.period, self.name,
                      self.dates[-n:] if self.dates else [])


def generate_sales(n: int = 720, seed: int = 42, spikes: bool = True) -> Series:
    """Synthetic daily shop sales with known structure.

    Base 120 + trend 0.08/day + weekly seasonality (+/-18) + annual
    seasonality (+/-8) + Gaussian noise (sigma 6). With ``spikes`` two
    promo weeks lift sales by ~35. Deterministic for a given seed.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    values = (
        120.0
        + 0.08 * t
        + 18.0 * np.sin(2 * np.pi * t / 7.0)
        + 8.0 * np.sin(2 * np.pi * t / 365.0 + 0.7)
        + rng.normal(0.0, 6.0, size=n)
    )
    if spikes:
        values[200:214] += 35.0
        values[500:514] += 35.0
    values = np.maximum(values, 1.0)
    return Series(values, period=7, name="daily-sales")


def generate_ar1(n: int = 300, phi: float = 0.8, seed: int = 7) -> Series:
    """Synthetic AR(1) series: y_t = phi * y_{t-1} + noise. Ground truth for
    the ARIMA tests."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=n)
    values = np.zeros(n)
    for i in range(1, n):
        values[i] = phi * values[i - 1] + noise[i]
    return Series(values, period=1, name="ar1")


def generate_trend(n: int = 120, slope: float = 2.0, seed: int = 3) -> Series:
    """Clean linear trend with light noise — the trend models must find it."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    return Series(50.0 + slope * t + rng.normal(0.0, 1.0, size=n),
                  period=1, name="trend")


def load_csv(path: str, value_column: str = "value") -> Series:
    """Load a one-column CSV (``date,value`` or just ``value``)."""
    values: list[float] = []
    dates: list[str] = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or value_column not in reader.fieldnames:
            raise ValueError(f"CSV must have a {value_column!r} column")
        for row in reader:
            values.append(float(row[value_column]))
            if "date" in row and row["date"]:
                dates.append(row["date"])
    return Series(np.array(values), period=1, name=path, dates=dates)


def save_csv(series: Series, path: str) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "value"])
        for i, value in enumerate(series.values):
            date = series.dates[i] if i < len(series.dates) else str(i)
            writer.writerow([date, f"{value:.6f}"])
