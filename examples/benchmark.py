"""Benchmark: every candidate on the synthetic sales series, rolling-origin
backtest, horizon 30, 4 folds. Run: python examples/benchmark.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tsforecast.backtest import compare  # noqa: E402
from tsforecast.forecast import CANDIDATES  # noqa: E402
from tsforecast import generate_sales  # noqa: E402


def main() -> None:
    series = generate_sales()
    results = compare(CANDIDATES, series.values, series.period, 30, 4)
    print(f"Benchmark: {series.name}, {len(series)} points, horizon 30, 4 folds")
    for name, result in sorted(results.items(),
                               key=lambda kv: kv[1]["mean"]["mape"]):
        mean = result["mean"]
        print(f"{name:15s} MAPE {mean['mape']:6.2f}%  MAE {mean['mae']:7.2f}  "
              f"RMSE {mean['rmse']:7.2f}  MASE {mean['mase']:.2f}")


if __name__ == "__main__":
    main()
