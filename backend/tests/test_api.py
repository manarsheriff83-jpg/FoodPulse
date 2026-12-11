"""API tests on the real dataset (WFP Egypt 2010-2025) and the installed models."""
import pytest

MARKET = "National Average"


def forecast(client, commodity="Lentils", horizon=3, **extra):
    return client.post("/api/predict/price", json={"commodity": commodity, "market": MARKET,
                                                   "horizon": horizon, **extra})


# ---- metadata ----
def test_health(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok"
    assert r["prices"] == 2424
    assert set(r["models"]["loaded"]) == {"price_model", "trend_model", "anomaly_model"}
    assert r["models"]["errors"] == {}


def test_root_redirects_to_docs(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/docs"


def test_commodities_flags(client):
    comms = client.get("/api/commodities").json()
    assert len(comms) == 30
    assert sum(c["is_fresh"] for c in comms) == 14
    forecastable = {c["name"] for c in comms if c["can_forecast"]}
    assert forecastable == {"Beans (fava, dry)", "Lentils", "Pasta", "Rice", "Sugar", "Tomatoes"}


def test_models_status_reports_team_model(client):
    s = client.get("/api/models/status").json()
    assert s["models"]["price_model"]["source"] == "team"
    assert s["models"]["trend_model"]["source"] == "placeholder"


# ---- prices ----
def test_price_series(client):
    r = client.get("/api/prices", params={"commodity": "Rice"}).json()
    assert r["unit"] == "KG" and r["currency"] == "EGP"
    assert r["series"][0]["date"] == "2010-08-01"
    # month-over-month change only between consecutive months
    for prev, cur in zip(r["series"], r["series"][1:]):
        if cur["change_pct"] is not None:
            assert (cur["date"][:7] > prev["date"][:7])


def test_price_series_unknown_commodity(client):
    assert client.get("/api/prices", params={"commodity": "Caviar"}).status_code == 404


def test_latest_prices_fresh_first(client):
    rows = client.get("/api/prices/latest").json()
    flags = [r["is_fresh"] for r in rows]
    assert flags == sorted(flags, reverse=True)


# ---- analytics ----
def test_summary(client):
    s = client.get("/api/analytics/summary").json()
    assert s["latest_date"] == "2025-04-01"
    assert s["fresh_commodities"] == 14
    assert s["exchange_rate"] == pytest.approx(51.02, abs=0.01)


@pytest.mark.parametrize("path,params", [
    ("/api/analytics/top-movers", {}),
    ("/api/analytics/volatility", {"group_by": "category"}),
    ("/api/analytics/correlation", {"country": "Egypt", "window": 12}),
    ("/api/analytics/correlation", {"country": "Egypt", "window": 1}),
    ("/api/analytics/seasonality", {"commodity": "Rice"}),
    ("/api/analytics/currency-view", {"commodity": "Rice"}),
    ("/api/trends", {}),
    ("/api/anomalies", {"limit": 5}),
])
def test_analytics_endpoints_respond(client, path, params):
    assert client.get(path, params=params).status_code == 200


def test_correlation_with_dollar_is_positive(client):
    c = client.get("/api/analytics/correlation", params={"country": "Egypt"}).json()
    assert c["with_price"]["exchange_rate_change"] > 0.5


# ---- forecasts ----
def test_forecast_shape(client):
    r = forecast(client, horizon=6)
    assert r.status_code == 200
    d = r.json()
    assert len(d["forecast"]) == 6
    assert d["model_name"] == "Random Forest (team)"
    for p in d["forecast"]:
        assert p["lower"] <= p["price"] <= p["upper"]
    # the trend follows the team's forecast while the trend model is a placeholder
    assert d["trend"]["source"] == "price_model"


def test_forecast_is_stored_once(client):
    first = forecast(client, "Rice", 3).json()["forecast_id"]
    second = forecast(client, "Rice", 3).json()["forecast_id"]
    assert first == second
    run = client.get(f"/api/forecasts/{first}").json()
    assert run["request_count"] >= 2 and len(run["points"]) == 3


def test_forecast_not_saved_when_asked(client):
    assert forecast(client, "Pasta", 2, save=False).json()["forecast_id"] is None


@pytest.mark.parametrize("body,status", [
    ({"commodity": "Eggs (medium size)"}, 422),   # not covered by the price model
    ({"commodity": "Lentils", "horizon": 13}, 422),
    ({"commodity": "Lentils", "horizon": 0}, 422),
])
def test_forecast_rejects_bad_requests(client, body, status):
    payload = {"market": MARKET, "horizon": 3, **body}
    r = client.post("/api/predict/price", json=payload)
    assert r.status_code == status
    assert r.json()["detail"]


def test_backtest_and_accuracy(client):
    d = forecast(client, "Tomatoes", 6, as_of="2024-01-01").json()
    assert d["last_date"] <= "2024-01-01" and d["as_of"] == "2024-01-01"
    acc = client.get("/api/forecasts/accuracy", params={"commodity": "Tomatoes"}).json()
    assert acc["checked"] > 0
    assert acc["mae"] is not None and 0 <= acc["within_range_pct"] <= 100


def test_delete_forecast(client):
    fid = forecast(client, "Sugar", 1).json()["forecast_id"]
    assert client.delete(f"/api/forecasts/{fid}").status_code == 204
    assert client.get(f"/api/forecasts/{fid}").status_code == 404
    assert client.delete(f"/api/forecasts/{fid}").status_code == 404
