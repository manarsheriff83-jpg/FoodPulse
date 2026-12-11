"""Test setup for the Streamlit app.

- Pages are run headless with Streamlit's AppTest (no browser needed).
- `live` tests need the API running (FOODPULSE_API_URL, default http://localhost:8000);
  they are skipped when it is not reachable.
"""
import sys
from pathlib import Path

import pytest
import requests

FRONTEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRONTEND))

from core import api  # noqa: E402

PAGES = ["dashboard", "prices", "forecast", "anomalies", "insights", "system"]


def page_path(name: str) -> str:
    return str(FRONTEND / "views" / f"{name}.py")


@pytest.fixture(autouse=True)
def fresh_cache():
    api.clear_cache()
    yield
    api.clear_cache()


@pytest.fixture
def api_down(monkeypatch):
    """Point the client at a port where nothing listens."""
    monkeypatch.setattr(api, "API_URL", "http://127.0.0.1:9")


@pytest.fixture(scope="session")
def live_api():
    try:
        requests.get(f"{api.API_URL}/api/health", timeout=3).raise_for_status()
    except requests.RequestException:
        pytest.skip(f"API not reachable at {api.API_URL}: start the backend to run the live tests")
    return api.API_URL
