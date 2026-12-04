"""Demo: synthetic daily sales (720 days) -> backtest scoreboard -> 30-day
forecast with intervals. Run: python examples/demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tsforecast import Forecaster, generate_sales  # noqa: E402


def main() -> None:
    series = generate_sales()
    print(f"Series: {series.name} — {len(series)} daily points, period 7")
    print(f"Last value: {series.values[-1]:.1f}, "
          f"mean: {series.values.mean():.1f}")
    result = Forecaster(horizon=30).fit(series)
    print()
    print(result.summary())
    print()
    print("30-day forecast (first 5 and last 5):")
    for i in list(range(5)) + list(range(25, 30)):
        print(f"  +{i + 1:2d}d  {result.forecast[i]:8.2f} "
              f"[{result.lower[i]:8.2f}, {result.upper[i]:8.2f}]")
    ens = Forecaster(horizon=30).ensemble_forecast(series)
    print(f"\nEnsemble 30-day mean: {ens.forecast.mean():.2f} "
          f"(winner single model: {result.best_model})")


if __name__ == "__main__":
    main()
