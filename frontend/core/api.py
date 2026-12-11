"""Client for the FoodPulse API (FastAPI backend).

Every page talks to the backend through this module only. The API address comes from
the FOODPULSE_API_URL environment variable (default http://localhost:8000).
GET requests are cached for a few minutes; forecasts (POST) are never cached.
"""
from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

API_URL = os.environ.get("FOODPULSE_API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 60
_session = requests.Session()


class ApiError(Exception):
    """The API could not be reached or answered with an error."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _request(method: str, path: str, params: dict | None = None, body: dict | None = None) -> Any:
    params = {k: v for k, v in (params or {}).items() if v not in (None, "")}
    try:
        r = _session.request(method, f"{API_URL}{path}", params=params, json=body, timeout=TIMEOUT)
    except requests.RequestException:
        raise ApiError(0, f"Cannot reach the API at {API_URL}. Start the backend and refresh.") from None
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = None
        if isinstance(detail, list):  # FastAPI validation errors
            detail = "; ".join(str(d.get("msg", d)) for d in detail)
        raise ApiError(r.status_code, detail or f"API error {r.status_code}")
    return r.json() if r.content else None


@st.cache_data(ttl=300, show_spinner=False)
def _get(path: str, **params) -> Any:
    return _request("GET", path, params)


def clear_cache() -> None:
    _get.clear()


# ---- metadata ----
def health() -> dict:
    return _request("GET", "/api/health")


def countries() -> list[dict]:
    return _get("/api/countries")


def markets(country: str | None = None) -> list[dict]:
    return _get("/api/markets", country=country)


def commodities(country: str | None = None, market: str | None = None) -> list[dict]:
    return _get("/api/commodities", country=country, market=market)


def models_status() -> dict:
    return _request("GET", "/api/models/status")


# ---- prices ----
def price_series(commodity: str, market: str | None = None, country: str | None = None,
                 start: str | None = None, end: str | None = None) -> dict:
    return _get("/api/prices", commodity=commodity, market=market, country=country, start=start, end=end)


def latest_prices(country: str | None = None) -> list[dict]:
    return _get("/api/prices/latest", country=country)


# ---- analytics ----
def summary(country: str | None = None) -> dict:
    return _get("/api/analytics/summary", country=country)


def top_movers(country: str | None = None, months: int = 12, limit: int = 8) -> dict:
    return _get("/api/analytics/top-movers", country=country, months=months, limit=limit)


def volatility(country: str | None = None, group_by: str = "commodity") -> list[dict]:
    return _get("/api/analytics/volatility", country=country, group_by=group_by)


def correlation(country: str, window: int = 12, commodity: str | None = None) -> dict:
    return _get("/api/analytics/correlation", country=country, window=window, commodity=commodity)


def seasonality(commodity: str, country: str | None = None) -> list[dict]:
    return _get("/api/analytics/seasonality", commodity=commodity, country=country)


def currency_view(commodity: str, country: str | None = None) -> dict:
    return _get("/api/analytics/currency-view", commodity=commodity, country=country)


# ---- predictions ----
def forecast(commodity: str, market: str, horizon: int, as_of: str | None = None, save: bool = True) -> dict:
    return _request("POST", "/api/predict/price",
                    body={"commodity": commodity, "market": market, "horizon": horizon,
                          "as_of": as_of, "save": save})


def trends(country: str | None = None) -> dict:
    return _get("/api/trends", country=country)


def anomalies(country: str | None = None, commodity: str | None = None, market: str | None = None,
              limit: int = 100, include_series: bool = False) -> dict:
    return _get("/api/anomalies", country=country, commodity=commodity, market=market,
                limit=limit, include_series=include_series)


# ---- stored forecasts (database) ----
def stored_forecasts(commodity: str | None = None, market: str | None = None, limit: int = 50) -> list[dict]:
    return _request("GET", "/api/forecasts", {"commodity": commodity, "market": market, "limit": limit})


def forecast_accuracy(commodity: str | None = None, market: str | None = None) -> dict:
    return _request("GET", "/api/forecasts/accuracy", {"commodity": commodity, "market": market})


def delete_forecast(forecast_id: int) -> None:
    _request("DELETE", f"/api/forecasts/{forecast_id}")
