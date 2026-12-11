"""Create the tables and load the processed CSVs into the database.

Re-running it is safe: it drops and recreates all tables, then reloads.

Usage:
    python scripts/seed_db.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import insert

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.database import Base, SessionLocal, engine  # noqa: E402
from app.models import (  # noqa: E402
    Category, Commodity, Country, EconomicIndicator, Market, Price, Weather,
)


def _none(v):
    return None if pd.isna(v) else v


def load_csv(name: str, required: bool) -> pd.DataFrame | None:
    path = settings.data_dir / name
    if not path.exists():
        if required:
            raise SystemExit(f"Missing required file: {path}")
        print(f"- {name} not found, skipped")
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    df["date"] = df["date"].dt.to_period("M").dt.to_timestamp().dt.date
    return df


def main() -> None:
    prices = load_csv("food_prices.csv", required=True)
    econ = load_csv("economic_indicators.csv", required=False)
    weather = load_csv("weather.csv", required=False)

    print(f"Database: {engine.url.render_as_string(hide_password=True)}")
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    with SessionLocal() as db:
        # --- dimensions ---
        country_info = {}
        if econ is not None:
            for _, r in econ.drop_duplicates("country").iterrows():
                country_info[r["country"]] = (_none(r.get("iso3")), _none(r.get("currency")))
        currencies = prices.drop_duplicates("country").set_index("country")["currency"].to_dict()
        countries = {}
        for name in sorted(set(prices["country"]) | set(country_info)):
            iso3, cur = country_info.get(name, (None, currencies.get(name)))
            c = Country(name=name, iso3=iso3, currency=cur or currencies.get(name))
            db.add(c)
            countries[name] = c
        db.flush()

        categories = {}
        for name in sorted(prices["category"].dropna().unique()):
            categories[name] = Category(name=name)
            db.add(categories[name])
        db.flush()

        commodities = {}
        for _, r in prices.drop_duplicates("commodity").iterrows():
            c = Commodity(name=r["commodity"], unit=_none(r["unit"]),
                          category_id=categories[r["category"]].id if _none(r["category"]) else None)
            db.add(c)
            commodities[r["commodity"]] = c
        db.flush()

        markets = {}
        for _, r in prices.drop_duplicates(["country", "market"]).iterrows():
            m = Market(name=r["market"], admin1=_none(r.get("admin1")),
                       latitude=_none(r.get("latitude")), longitude=_none(r.get("longitude")),
                       country_id=countries[r["country"]].id)
            db.add(m)
            markets[(r["country"], r["market"])] = m
        db.flush()

        # --- facts ---
        prices = prices.drop_duplicates(["date", "country", "market", "commodity", "pricetype"])
        rows = [
            {
                "commodity_id": commodities[r.commodity].id,
                "market_id": markets[(r.country, r.market)].id,
                "date": r.date,
                "price": float(r.price),
                "usd_price": _none(getattr(r, "usdprice", None)),
                "currency": _none(r.currency),
                "price_type": r.pricetype if _none(r.pricetype) else "Retail",
            }
            for r in prices.itertuples(index=False)
            if _none(r.price) is not None and r.price > 0
        ]
        db.execute(insert(Price), rows)
        print(f"prices: {len(rows):,} rows")

        if econ is not None:
            econ_rows = [
                {"country_id": countries[r.country].id, "date": r.date,
                 "inflation_rate": _none(r.inflation_rate), "exchange_rate": _none(r.exchange_rate),
                 "cpi": _none(getattr(r, "cpi", None))}
                for r in econ.drop_duplicates(["date", "country"]).itertuples(index=False)
            ]
            db.execute(insert(EconomicIndicator), econ_rows)
            print(f"economic_indicators: {len(econ_rows):,} rows")

        if weather is not None:
            w_rows = [
                {"country_id": countries[r.country].id, "admin1": r.admin1, "date": r.date,
                 "avg_temp": _none(r.avg_temp), "rainfall_mm": _none(r.rainfall_mm)}
                for r in weather.drop_duplicates(["date", "country", "admin1"]).itertuples(index=False)
                if r.country in countries
            ]
            db.execute(insert(Weather), w_rows)
            print(f"weather: {len(w_rows):,} rows")

        db.commit()
    print(f"Done: {len(countries)} countries, {len(markets)} markets, {len(commodities)} commodities")


if __name__ == "__main__":
    main()
