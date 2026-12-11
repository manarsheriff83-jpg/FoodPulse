"""Store forecasts in the database and compare them with the prices that came later."""
from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ..models import Commodity, ForecastPoint, ForecastRun, Market, Price


def _ids(db: Session, commodity: str, market: str) -> tuple[int, int]:
    cid = db.scalar(select(Commodity.id).where(Commodity.name == commodity))
    mid = db.scalar(select(Market.id).where(Market.name == market))
    if cid is None or mid is None:
        raise LookupError(f"Unknown commodity or market: {commodity} / {market}")
    return cid, mid


def save_forecast(db: Session, result: dict) -> ForecastRun:
    """Save the response of /api/predict/price. The same forecast is stored once."""
    cid, mid = _ids(db, result["commodity"], result["market"])
    base_date = date.fromisoformat(result["last_date"])
    model_name = result.get("model_name") or "unknown"
    model_version = result.get("model_version") or "unknown"
    horizon = len(result["forecast"])
    run = db.scalar(select(ForecastRun).where(
        ForecastRun.commodity_id == cid, ForecastRun.market_id == mid, ForecastRun.base_date == base_date,
        ForecastRun.horizon == horizon, ForecastRun.model_name == model_name,
        ForecastRun.model_version == model_version))
    now = datetime.now(timezone.utc)
    if run is None:
        run = ForecastRun(commodity_id=cid, market_id=mid, base_date=base_date, base_price=result["last_price"],
                          horizon=horizon, model_name=model_name, model_version=model_version,
                          created_at=now, last_requested_at=now, request_count=1)
        db.add(run)
    else:
        run.last_requested_at = now
        run.request_count += 1
        run.points.clear()
        db.flush()
    run.trend = (result.get("trend") or {}).get("label")
    run.expected_change_pct = result.get("expected_change_pct")
    for step, p in enumerate(result["forecast"], start=1):
        run.points.append(ForecastPoint(step=step, target_date=date.fromisoformat(p["date"]),
                                        price=p["price"], lower=p["lower"], upper=p["upper"]))
    db.commit()
    return run


def _run_dict(run: ForecastRun) -> dict:
    return {
        "id": run.id,
        "commodity": run.commodity.name,
        "market": run.market.name,
        "base_date": run.base_date.isoformat(),
        "base_price": run.base_price,
        "horizon": run.horizon,
        "model_name": run.model_name,
        "model_version": run.model_version,
        "trend": run.trend,
        "expected_change_pct": run.expected_change_pct,
        "created_at": run.created_at.isoformat(),
        "last_requested_at": run.last_requested_at.isoformat(),
        "request_count": run.request_count,
        "points": [{"step": p.step, "date": p.target_date.isoformat(), "price": p.price,
                    "lower": p.lower, "upper": p.upper} for p in run.points],
    }


def list_forecasts(db: Session, commodity: str | None = None, market: str | None = None,
                   limit: int = 50) -> list[dict]:
    stmt = (select(ForecastRun)
            .options(selectinload(ForecastRun.points), selectinload(ForecastRun.commodity),
                     selectinload(ForecastRun.market))
            .join(Commodity, ForecastRun.commodity_id == Commodity.id)
            .join(Market, ForecastRun.market_id == Market.id)
            .order_by(ForecastRun.last_requested_at.desc())
            .limit(limit))
    if commodity:
        stmt = stmt.where(Commodity.name == commodity)
    if market:
        stmt = stmt.where(Market.name == market)
    return [_run_dict(r) for r in db.scalars(stmt)]


def get_forecast(db: Session, run_id: int) -> dict | None:
    run = db.get(ForecastRun, run_id)
    return _run_dict(run) if run else None


def delete_forecast(db: Session, run_id: int) -> bool:
    run = db.get(ForecastRun, run_id)
    if run is None:
        return False
    db.delete(run)
    db.commit()
    return True


def accuracy(db: Session, commodity: str | None = None, market: str | None = None) -> dict:
    """Every stored forecast month whose real price is now known, with its error."""
    stmt = (select(ForecastRun.id.label("run_id"), Commodity.name.label("commodity"),
                   Market.name.label("market"), ForecastRun.base_date, ForecastRun.model_name,
                   ForecastRun.model_version, ForecastPoint.step, ForecastPoint.target_date,
                   ForecastPoint.price.label("predicted"), ForecastPoint.lower, ForecastPoint.upper,
                   Price.price.label("actual"))
            .join(ForecastPoint, ForecastPoint.run_id == ForecastRun.id)
            .join(Commodity, ForecastRun.commodity_id == Commodity.id)
            .join(Market, ForecastRun.market_id == Market.id)
            .join(Price, (Price.commodity_id == ForecastRun.commodity_id)
                  & (Price.market_id == ForecastRun.market_id)
                  & (Price.date == ForecastPoint.target_date)))
    if commodity:
        stmt = stmt.where(Commodity.name == commodity)
    if market:
        stmt = stmt.where(Market.name == market)
    df = pd.DataFrame(db.execute(stmt).mappings().all())
    if df.empty:
        return {"checked": 0, "mae": None, "mape": None, "within_range_pct": None, "by_step": [], "items": []}
    df["error"] = df["predicted"] - df["actual"]
    df["abs_pct_error"] = (df["error"].abs() / df["actual"]) * 100
    df["within_range"] = (df["actual"] >= df["lower"]) & (df["actual"] <= df["upper"])
    by_step = (df.groupby("step")
                 .agg(checked=("error", "size"), mae=("error", lambda e: e.abs().mean()),
                      mape=("abs_pct_error", "mean"))
                 .reset_index())
    df = df.sort_values(["target_date", "step"])
    for col in ("base_date", "target_date"):
        df[col] = pd.to_datetime(df[col]).dt.strftime("%Y-%m-%d")
    r4 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 4)  # noqa: E731
    return {
        "checked": int(len(df)),
        "mae": r4(df["error"].abs().mean()),
        "mape": r4(df["abs_pct_error"].mean()),
        "within_range_pct": r4(df["within_range"].mean() * 100),
        "by_step": [{k: (r4(v) if isinstance(v, float) else int(v)) for k, v in row.items()}
                    for row in by_step.to_dict("records")],
        "items": [{k: (r4(v) if isinstance(v, float) else (bool(v) if isinstance(v, (bool, np.bool_)) else
                                                         (int(v) if isinstance(v, np.integer) else v)))
                   for k, v in row.items()} for row in df.to_dict("records")],
    }
