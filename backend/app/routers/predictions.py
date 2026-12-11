from datetime import date

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..database import get_db
from ..ml.features import add_series_features, trend_label
from ..ml.registry import registry
from ..models import Price
from ..services.analytics import records
from ..services.data import FRESH_MONTHS, load_prices
from ..services.forecast_store import save_forecast
from ..services.forecasting import forecast, latest_trends

router = APIRouter(prefix="/api", tags=["Predictions"])


class ForecastRequest(BaseModel):
    commodity: str = Field(examples=["Rice"])
    market: str = Field(examples=["National Average"])
    horizon: int = Field(3, ge=1, le=12, description="Months ahead")
    as_of: date | None = Field(None, description="Forecast from this month, using only prices up to it "
                                                 "(back-test: compare with the prices that came after)")
    save: bool = Field(True, description="Store the forecast in the database")


class TrendRequest(BaseModel):
    commodity: str = Field(examples=["Rice"])
    market: str = Field(examples=["National Average"])


def _series(db: Session, commodity: str, market: str, as_of: date | None = None):
    df = load_prices(db, commodity=commodity, market=market, end=as_of)
    if len(df) < 4:
        raise HTTPException(404, "Not enough history for this commodity and market (need 4+ months)")
    newest_stmt = select(func.max(Price.date))
    if as_of:
        newest_stmt = newest_stmt.where(Price.date <= as_of)
    newest = pd.Timestamp(db.scalar(newest_stmt))
    last = df["date"].max()
    if last < newest - pd.DateOffset(months=FRESH_MONTHS):
        raise HTTPException(
            422,
            f"No recent data for {commodity}: its last price is from {last:%B %Y}. "
            f"Forecasts are only made for commodities with prices in the last {FRESH_MONTHS} months of the data.",
        )
    return df.sort_values("date")


def _source(key: str) -> str | None:
    """'team' or 'placeholder' for a loaded model, None if not loaded."""
    return registry.models[key].meta.get("source", "placeholder") if key in registry.models else None


def _model_error(exc: Exception):
    raise HTTPException(503, f"Model unavailable: {exc}")


@router.post("/predict/price")
def predict_price(req: ForecastRequest, db: Session = Depends(get_db)):
    """Forecast the price for the next `horizon` months (computed in real time)."""
    covered = registry.models["price_model"].commodities if "price_model" in registry.models else None
    if covered and req.commodity not in covered:
        raise HTTPException(422, f"The price model was not trained on {req.commodity}. "
                                 f"It covers: {', '.join(covered)}.")
    hist = _series(db, req.commodity, req.market, req.as_of)
    try:
        points = forecast(hist, req.horizon)
        feats = add_series_features(hist.copy()).iloc[[-1]]
        labels, probs = registry.predict_trend(feats)
    except (RuntimeError, ValueError) as exc:
        _model_error(exc)
    last = hist.iloc[-1]
    trend = {"label": labels[0], "probabilities": probs[0] if probs else None, "source": "trend_model"}
    if _source("price_model") == "team" and _source("trend_model") != "team":
        # the trend model is still a placeholder: take the direction from the team's price
        # forecast itself, so the page never shows a forecast going down with an "up" trend
        change = (points[0]["price"] / float(last["price"]) - 1) * 100
        threshold = registry.models["trend_model"].meta.get("threshold_pct", 2.0) if "trend_model" in registry.models else 2.0
        trend = {"label": trend_label(change, threshold), "probabilities": None,
                 "change_pct": round(change, 2), "source": "price_model"}
    result = {
        "commodity": req.commodity,
        "market": req.market,
        "country": last["country"],
        "currency": last["currency"],
        "unit": last["unit"],
        "last_date": last["date"].strftime("%Y-%m-%d"),
        "last_price": round(float(last["price"]), 2),
        "forecast": points,
        "expected_change_pct": round((points[-1]["price"] / float(last["price"]) - 1) * 100, 2),
        "trend": trend,
        "history": records(hist[["date", "price"]].tail(36)),
        "model_version": registry.meta.get("version"),
        "model_name": (registry.models["price_model"].meta.get("name") or "placeholder")
                      if "price_model" in registry.models else None,
        "as_of": req.as_of.isoformat() if req.as_of else None,
        "forecast_id": None,
    }
    if req.save:
        result["forecast_id"] = save_forecast(db, result).id
    return result


@router.post("/predict/trend")
def predict_trend(req: TrendRequest, db: Session = Depends(get_db)):
    """Classify next month's direction: up / stable / down."""
    hist = _series(db, req.commodity, req.market)
    try:
        feats = add_series_features(hist.copy()).iloc[[-1]]
        labels, probs = registry.predict_trend(feats)
    except (RuntimeError, ValueError) as exc:
        _model_error(exc)
    return {"commodity": req.commodity, "market": req.market,
            "last_date": hist["date"].iloc[-1].strftime("%Y-%m-%d"),
            "trend": labels[0], "probabilities": probs[0] if probs else None}


@router.get("/trends")
def trends(country: str | None = None, market: str | None = None, db: Session = Depends(get_db)):
    """Predicted direction for every commodity x market (latest month)."""
    df = load_prices(db, country=country, market=market)
    if df.empty:
        raise HTTPException(404, "No data")
    try:
        out = latest_trends(df)
    except (RuntimeError, ValueError) as exc:
        _model_error(exc)
    cols = ["commodity", "market", "country", "date", "price", "currency", "pct_change_1", "trend"]
    if "confidence" in out:
        cols.append("confidence")
    out = out[cols].assign(pct_change_1=out["pct_change_1"] * 100)
    counts = out["trend"].value_counts().to_dict()
    return {"counts": {k: int(v) for k, v in counts.items()}, "items": records(out)}


@router.get("/anomalies")
def anomalies(country: str | None = None, commodity: str | None = None, market: str | None = None,
              limit: int = Query(50, ge=1, le=500), include_series: bool = False,
              db: Session = Depends(get_db)):
    """Unusual / sudden price changes detected by the anomaly model."""
    df = load_prices(db, country=country, commodity=commodity, market=market, with_context=False)
    if df.empty:
        raise HTTPException(404, "No data")
    feats = add_series_features(df).dropna(subset=["price_lag_1"])
    try:
        flags, scores = registry.detect_anomalies(feats)
    except (RuntimeError, ValueError) as exc:
        _model_error(exc)
    feats = feats.assign(is_anomaly=flags, score=scores, change_pct=feats["pct_change_1"] * 100)
    cols = ["date", "commodity", "market", "country", "price", "price_lag_1", "change_pct", "score"]
    found = feats[feats["is_anomaly"]].sort_values("score", ascending=False)
    result = {
        "total_checked": int(len(feats)),
        "total_anomalies": int(len(found)),
        "items": records(found[cols].head(limit)),
    }
    if include_series and commodity and market:
        result["series"] = records(feats[["date", "price", "is_anomaly", "score"]].sort_values("date"))
    return result
