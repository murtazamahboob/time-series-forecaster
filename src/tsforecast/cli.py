"""CLI: ``tsforecast demo`` (synthetic sales, full pipeline),
``tsforecast forecast --csv FILE --horizon N``,
``tsforecast backtest --csv FILE --horizon N``,
``tsforecast benchmark`` (all models on the synthetic series).
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .backtest import compare
from .forecast import CANDIDATES, Forecaster
from .series import Series, generate_sales, load_csv


def _print_result(result, horizon: int) -> None:
    print(result.summary())
    print(f"\nFirst {min(5, horizon)} forecast points "
          f"(value [lower, upper]):")
    for i in range(min(5, horizon)):
        print(f"  +{i + 1:2d}d  {result.forecast[i]:8.2f} "
              f"[{result.lower[i]:8.2f}, {result.upper[i]:8.2f}]")


def cmd_demo(args) -> int:
    series = generate_sales()
    print(f"Series: {series.name}, {len(series)} daily points, period 7")
    result = Forecaster(horizon=args.horizon).fit(series)
    _print_result(result, args.horizon)
    ens = Forecaster(horizon=args.horizon).ensemble_forecast(series)
    print(f"\nEnsemble forecast mean: {ens.forecast.mean():.2f} "
          f"(single-model winner: {result.best_model})")
    return 0


def cmd_forecast(args) -> int:
    series = load_csv(args.csv)
    if args.period:
        series.period = args.period
    result = Forecaster(horizon=args.horizon).fit(series)
    _print_result(result, args.horizon)
    if args.json:
        payload = {
            "best_model": result.best_model,
            "forecast": [round(float(v), 3) for v in result.forecast],
            "lower": [round(float(v), 3) for v in result.lower],
            "upper": [round(float(v), 3) for v in result.upper],
        }
        print(json.dumps(payload, indent=2))
    return 0


def cmd_backtest(args) -> int:
    series = load_csv(args.csv)
    if args.period:
        series.period = args.period
    results = compare(CANDIDATES, series.values, series.period,
                      args.horizon, args.folds)
    for name, result in sorted(results.items(),
                               key=lambda kv: kv[1]["mean"]["mape"]):
        mean = result["mean"]
        print(f"{name:15s} MAPE {mean['mape']:6.2f}%  MAE {mean['mae']:7.2f}  "
              f"RMSE {mean['rmse']:7.2f}  MASE {mean['mase']:.2f}")
    return 0


def cmd_benchmark(args) -> int:
    series = generate_sales()
    results = compare(CANDIDATES, series.values, series.period,
                      args.horizon, args.folds)
    print(f"Benchmark: {series.name}, {len(series)} points, "
          f"horizon {args.horizon}, {args.folds} folds")
    for name, result in sorted(results.items(),
                               key=lambda kv: kv[1]["mean"]["mape"]):
        mean = result["mean"]
        print(f"{name:15s} MAPE {mean['mape']:6.2f}%  MAE {mean['mae']:7.2f}  "
              f"RMSE {mean['rmse']:7.2f}  MASE {mean['mase']:.2f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tsforecast",
        description="Forecast a time series from scratch (NumPy only).")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the bundled synthetic demo")
    demo.add_argument("--horizon", type=int, default=30)
    demo.set_defaults(func=cmd_demo)

    fc = sub.add_parser("forecast", help="forecast a CSV series")
    fc.add_argument("--csv", required=True)
    fc.add_argument("--horizon", type=int, default=30)
    fc.add_argument("--period", type=int, default=0)
    fc.add_argument("--json", action="store_true")
    fc.set_defaults(func=cmd_forecast)

    bt = sub.add_parser("backtest", help="rolling-origin backtest of all models")
    bt.add_argument("--csv", required=True)
    bt.add_argument("--horizon", type=int, default=30)
    bt.add_argument("--folds", type=int, default=4)
    bt.add_argument("--period", type=int, default=0)
    bt.set_defaults(func=cmd_backtest)

    bench = sub.add_parser("benchmark", help="benchmark all models on synthetic sales")
    bench.add_argument("--horizon", type=int, default=30)
    bench.add_argument("--folds", type=int, default=4)
    bench.set_defaults(func=cmd_benchmark)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
