"""Load price data joined with economic and weather context as a DataFrame."""
from __future__ import annotations

from datetime import date

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Category, Commodity, Country, EconomicIndicator, Market, Price, Weather

# A series is "fresh" (still tracked) if its last price is at most this many months
# older than the newest price in the data. Older series stop being forecast.
FRESH_MONTHS = 6


def load_prices(
    db: Session,
    commodity: str | None = None,
    market: str | None = None,
    country: str | None = None,
    start: date | None = None,
    end: date | None = None,
    with_context: bool = True,
) -> pd.DataFrame:
    stmt = (
        select(
            Price.date, Price.price, Price.usd_price, Price.currency,
            Commodity.name.label("commodity"), Commodity.unit,
            Category.name.label("category"),
            Market.name.label("market"), Market.admin1, Market.country_id,
            Country.name.label("country"),
        )
        .join(Commodity, Price.commodity_id == Commodity.id)
        .outerjoin(Category, Commodity.category_id == Category.id)
        .join(Market, Price.market_id == Market.id)
        .join(Country, Market.country_id == Country.id)
    )
    if commodity:
        stmt = stmt.where(Commodity.name == commodity)
    if market:
        stmt = stmt.where(Market.name == market)
    if country:
        stmt = stmt.where(Country.name == country)
    if start:
        stmt = stmt.where(Price.date >= start)
    if end:
        stmt = stmt.where(Price.date <= end)

    df = pd.DataFrame(db.execute(stmt).mappings().all())
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    if with_context:
        df = attach_context(db, df)
    return df


def attach_context(db: Session, df: pd.DataFrame) -> pd.DataFrame:
    econ = pd.DataFrame(db.execute(select(
        EconomicIndicator.country_id, EconomicIndicator.date,
        EconomicIndicator.inflation_rate, EconomicIndicator.exchange_rate,
    )).mappings().all())
    weather = pd.DataFrame(db.execute(select(
        Weather.country_id, Weather.admin1, Weather.date, Weather.avg_temp, Weather.rainfall_mm,
    )).mappings().all())
    if not econ.empty:
        econ["date"] = pd.to_datetime(econ["date"])
        econ = econ.sort_values(["country_id", "date"])
        # exchange-rate change from the previous calendar month (NaN across a gap)
        prev = econ.groupby("country_id")[["date", "exchange_rate"]].shift(1)
        consecutive = prev["date"] == econ["date"] - pd.DateOffset(months=1)
        econ["fx_change_1"] = (pd.to_numeric(econ["exchange_rate"], errors="coerce")
                               - pd.to_numeric(prev["exchange_rate"], errors="coerce")).where(consecutive)
        df = df.merge(econ, on=["country_id", "date"], how="left")
    if not weather.empty:
        weather["date"] = pd.to_datetime(weather["date"])
        df = df.merge(weather, on=["country_id", "admin1", "date"], how="left")
    return df


def load_economic(db: Session, country: str | None = None) -> pd.DataFrame:
    stmt = select(
        Country.name.label("country"), EconomicIndicator.date,
        EconomicIndicator.inflation_rate, EconomicIndicator.exchange_rate, EconomicIndicator.cpi,
    ).join(Country, EconomicIndicator.country_id == Country.id)
    if country:
        stmt = stmt.where(Country.name == country)
    df = pd.DataFrame(db.execute(stmt).mappings().all())
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def fresh_cutoff(df: pd.DataFrame, months: int = FRESH_MONTHS) -> pd.Timestamp:
    """Oldest last-date a series can have and still count as recent."""
    return pd.to_datetime(df["date"]).max() - pd.DateOffset(months=months)
