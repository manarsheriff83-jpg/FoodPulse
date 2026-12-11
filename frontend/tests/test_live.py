"""Integration tests: every page against the running API (real data and models).

Start the backend first (http://localhost:8000), then:  pytest
"""
import pytest
from streamlit.testing.v1 import AppTest

from conftest import PAGES, page_path


def run(name: str) -> AppTest:
    at = AppTest.from_file(page_path(name), default_timeout=60).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    return at


@pytest.mark.parametrize("name", PAGES)
def test_page_renders(live_api, name):
    run(name)


def test_dashboard_numbers(live_api):
    at = run("dashboard")
    labels = {m.label: m.value for m in at.metric}
    assert labels["USD / EGP"] == "51.02"
    assert "Anomalies detected" in labels


def test_forecast_page_runs_and_saves(live_api):
    at = run("forecast")
    assert at.selectbox[1].options  # forecastable commodities
    at.selectbox[1].select("Rice")
    at.button[0].click().run(timeout=60)
    assert not at.exception and not at.error
    values = {m.label: m.value for m in at.metric}
    assert values["Last known price"] == "28.99"
    assert any("Saved to the database as forecast #" in c.value for c in at.caption)


def test_forecast_backtest(live_api):
    at = run("forecast")
    at.selectbox[1].select("Tomatoes")
    at.radio[0].set_value("A past month (back-test)").run()
    at.button[0].click().run(timeout=60)
    assert not at.exception and not at.error
    assert any("back-test from" in c.value for c in at.caption)
    assert any(m.label == "Months checked" for m in at.metric)


def test_price_explorer_usd(live_api):
    at = run("prices")
    at.radio[0].set_value("US dollar").run()
    assert not at.exception and not at.error


def test_insights_switches(live_api):
    at = run("insights")
    at.selectbox[1].select("Tomatoes").run()
    assert not at.exception and not at.error
