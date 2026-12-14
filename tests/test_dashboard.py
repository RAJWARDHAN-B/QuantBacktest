from pathlib import Path
from shutil import copyfile

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from quant_backtester.performance import performance_report


def test_dashboard_backtests_show_metrics_when_switching_universes(tmp_path, monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    data = tmp_path / "data"
    data.mkdir()
    fixture = root / "tests" / "fixtures" / "sample_ohlcv.csv"
    copyfile(fixture, data / "AAA.csv")
    copyfile(fixture, data / "BBB.csv")
    monkeypatch.chdir(tmp_path)

    app = AppTest.from_file(
        str(root / "src" / "quant_backtester" / "dashboard.py"), default_timeout=20
    ).run()
    app.button[0].click().run()
    assert not app.exception
    result = app.session_state["backtest_result"]
    assert app.session_state["backtest_metrics"] == performance_report(result.equity_curve, result.trades)
    assert len(app.metric) == 5

    app.radio[0].set_value("Multi-asset").run()
    app.multiselect[0].set_value([Path("data/AAA.csv"), Path("data/BBB.csv")])
    app.button[0].click().run()
    assert not app.exception
    result = app.session_state["backtest_result"]
    assert app.session_state["backtest_metrics"] == performance_report(result.equity_curve, result.trades)
    assert len(app.metric) == 5

    app.radio[0].set_value("Single asset").run()
    app.button[0].click().run()
    assert not app.exception
    result = app.session_state["backtest_result"]
    assert app.session_state["backtest_metrics"] == performance_report(result.equity_curve, result.trades)
    assert len(app.metric) == 5
