import subprocess
import sys

import pytest

from tsforecast.cli import main


def test_cli_demo_runs(capsys):
    assert main(["demo", "--horizon", "7"]) == 0
    out = capsys.readouterr().out
    assert "Best model" in out
    assert "holt-winters" in out or "arima" in out


def test_cli_benchmark_runs(capsys):
    assert main(["benchmark", "--horizon", "14", "--folds", "2"]) == 0
    out = capsys.readouterr().out
    assert "MAPE" in out


def test_cli_forecast_csv(tmp_path, capsys):
    from tsforecast.series import generate_sales, save_csv

    path = tmp_path / "sales.csv"
    save_csv(generate_sales(), str(path))
    assert main(["forecast", "--csv", str(path), "--horizon", "7", "--period", "7"]) == 0
    out = capsys.readouterr().out
    assert "Best model" in out


def test_cli_backtest_csv(tmp_path, capsys):
    from tsforecast.series import generate_sales, save_csv

    path = tmp_path / "sales.csv"
    save_csv(generate_sales(), str(path))
    assert main(["backtest", "--csv", str(path), "--horizon", "14", "--folds", "2"]) == 0
    out = capsys.readouterr().out
    assert "MAPE" in out


def test_demo_script_runs():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "examples" / "demo.py")],
        cwd=str(root),
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "30-day forecast" in result.stdout
