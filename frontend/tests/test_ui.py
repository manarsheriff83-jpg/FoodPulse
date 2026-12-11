"""Formatting helpers and behaviour when the API is down."""
import pytest
from streamlit.testing.v1 import AppTest

from conftest import PAGES, page_path
from core import api, ui


@pytest.mark.parametrize("value,expected", [
    (12.345, "+12.3%"), (-4.0, "-4.0%"), (0.01, "0.0%"), (-0.04, "0.0%"), (None, "—"), (float("nan"), "—"),
])
def test_pct(value, expected):
    assert ui.pct(value) == expected


def test_num_and_month():
    assert ui.num(1234.5) == "1,234.50"
    assert ui.num(None) == "—"
    assert ui.month("2025-04-01") == "Apr 2025"


def test_arrow():
    assert ui.arrow(5) == "▲" and ui.arrow(-5) == "▼" and ui.arrow(0.01) == "●"


def test_trend_label():
    assert ui.trend_label("up") == "▲ Up"
    assert ui.trend_label("down") == "▼ Down"
    assert ui.trend_label(None) == "—"


def test_client_raises_clear_error_when_api_down(api_down):
    with pytest.raises(api.ApiError) as exc:
        api.health()
    assert exc.value.status == 0
    assert "Cannot reach the API" in exc.value.detail


@pytest.mark.parametrize("name", PAGES)
def test_pages_show_error_when_api_down(api_down, name):
    at = AppTest.from_file(page_path(name), default_timeout=30).run()
    assert not at.exception, at.exception
    assert any("Cannot reach the API" in e.value for e in at.error)
