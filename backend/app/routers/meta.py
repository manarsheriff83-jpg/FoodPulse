import pandas as pd
from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..ml.registry import registry
from ..models import Category, Commodity, Country, Market, Price
from ..services.data import FRESH_MONTHS

router = APIRouter(prefix="/api", tags=["Metadata"])


@router.get("/health")
def health(db: Session = Depends(get_db)):
    return {
        "status": "ok",
        "database": db.get_bind().dialect.name,
        "prices": db.scalar(select(func.count(Price.id))),
        "models": registry.status(),
    }


@router.get("/countries")
def countries(db: Session = Depends(get_db)):
    rows = db.execute(select(Country.id, Country.name, Country.iso3, Country.currency).order_by(Country.name))
    return [dict(r._mapping) for r in rows]


@router.get("/markets")
def markets(country: str | None = None, db: Session = Depends(get_db)):
    stmt = (select(Market.id, Market.name, Market.admin1, Market.latitude, Market.longitude,
                   Country.name.label("country"), Country.currency)
            .join(Country).order_by(Country.name, Market.name))
    if country:
        stmt = stmt.where(Country.name == country)
    return [dict(r._mapping) for r in db.execute(stmt)]


@router.get("/commodities")
def commodities(country: str | None = None, market: str | None = None, db: Session = Depends(get_db)):
    """Commodities with prices in the given country / market.

    `is_fresh` is false when a commodity stopped being tracked (its last price is more
    than FRESH_MONTHS months older than the newest price in the data).
    `can_forecast` is true when it is fresh and the price model was trained on it.
    """
    stmt = (select(Commodity.id, Commodity.name, Commodity.unit, Category.name.label("category"),
                   func.min(Price.date).label("first_date"), func.max(Price.date).label("last_date"),
                   func.count(Price.id).label("observations"))
            .outerjoin(Category, Commodity.category_id == Category.id)
            .join(Price, Price.commodity_id == Commodity.id)
            .join(Market, Price.market_id == Market.id)
            .join(Country, Market.country_id == Country.id)
            .group_by(Commodity.id, Commodity.name, Commodity.unit, Category.name)
            .order_by(Category.name, Commodity.name))
    if country:
        stmt = stmt.where(Country.name == country)
    if market:
        stmt = stmt.where(Market.name == market)
    rows = [dict(r._mapping) for r in db.execute(stmt)]
    covered = registry.models["price_model"].commodities if "price_model" in registry.models else None
    if rows:
        newest = max(r["last_date"] for r in rows)
        cutoff = (pd.Timestamp(newest) - pd.DateOffset(months=FRESH_MONTHS)).date()
        for r in rows:
            r["is_fresh"] = r["last_date"] >= cutoff
            # can be forecast: still tracked and covered by the price model
            r["can_forecast"] = r["is_fresh"] and (not covered or r["name"] in covered)
    return rows


@router.get("/models/status", tags=["Models"])
def models_status():
    return registry.status()


@router.post("/models/reload", tags=["Models"])
def models_reload():
    """Reload models from ml_models/ after Person 3 drops new files."""
    registry.load(settings.models_dir)
    return registry.status()
