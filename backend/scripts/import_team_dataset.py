"""Convert the team's integrated dataset into the platform's CSV format (docs/DATA_CONTRACT.md).

Input  (data/raw/):
  integrated_dataset.csv       deliverable of the Data Engineering step (17 columns)
  exchange_rates_monthly.csv   optional; monthly USD/EGP for every month.
                               If missing, it is derived from the exchange_rate column.

Output (data/processed/):
  food_prices.csv
  economic_indicators.csv

Cleaning decisions (based on the team's EDA):
  - "National Average" (2010-2022) and "Cairo (national average)" (2021-2025) are the same
    national series renamed (78% identical prices where they overlap), so they become one
    market "National Average". In overlapping months the newer series is kept.
  - Commodities with fewer than MIN_OBS observations are dropped (e.g. "Milk (L)" has 2).
  - The dataset covers Egypt only, so country = "Egypt".

Usage:
    python scripts/import_team_dataset.py
    python scripts/seed_db.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"

COUNTRY, ISO3 = "Egypt", "EGY"
MARKET = "National Average"
NEWER_SERIES = "Cairo (national average)"
MIN_OBS = 6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=RAW / "integrated_dataset.csv")
    ap.add_argument("--fx", type=Path, default=RAW / "exchange_rates_monthly.csv")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    d = pd.read_csv(args.input, parse_dates=["date"])
    print(f"input: {d.shape}")
    d = d[d["price"] > 0].copy()
    d["date"] = d["date"].dt.to_period("M").dt.to_timestamp()

    # one national series: prefer the newer "Cairo (national average)" rows when both exist
    d["_priority"] = (d["market"] == NEWER_SERIES).astype(int)
    d = (d.sort_values("_priority", ascending=False)
           .drop_duplicates(["date", "commodity", "pricetype"])
           .drop(columns="_priority"))

    counts = d["commodity"].value_counts()
    dropped = counts[counts < MIN_OBS]
    if len(dropped):
        print(f"dropped (< {MIN_OBS} observations): {dropped.to_dict()}")
    d = d[d["commodity"].isin(counts[counts >= MIN_OBS].index)]

    prices = pd.DataFrame({
        "date": d["date"].dt.strftime("%Y-%m-%d"),
        "country": COUNTRY,
        "admin1": "National",
        "market": MARKET,
        "latitude": None,
        "longitude": None,
        "category": d["category"],
        "commodity": d["commodity"],
        "unit": d["unit"],
        "currency": d["currency"],
        "pricetype": d["pricetype"],
        "price": d["price"].round(4),
        "usdprice": d["usdprice"],
    }).sort_values(["commodity", "date"])

    if args.fx.exists():
        fx = pd.read_csv(args.fx, parse_dates=["date"])
    else:
        fx = d.groupby("date", as_index=False)["exchange_rate"].mean()
    # keep the months covered by the prices (+12 months before, for year-over-year changes)
    start = d["date"].min() - pd.DateOffset(months=12)
    fx = fx[(fx["date"] >= start) & (fx["date"] <= d["date"].max())].sort_values("date")
    econ = pd.DataFrame({
        "date": fx["date"].dt.strftime("%Y-%m-%d"),
        "country": COUNTRY,
        "iso3": ISO3,
        "currency": "EGP",
        "exchange_rate": fx["exchange_rate"].round(4),
        "cpi": None,             # not available in the team's data
        "inflation_rate": None,  # not available in the team's data
    })

    args.out.mkdir(parents=True, exist_ok=True)
    prices.to_csv(args.out / "food_prices.csv", index=False)
    econ.to_csv(args.out / "economic_indicators.csv", index=False)
    stale_weather = args.out / "weather.csv"
    if stale_weather.exists():  # sample weather would not match the real data
        stale_weather.unlink()
        print("removed old weather.csv (no weather data in the team's dataset)")

    print(f"food_prices.csv: {len(prices):,} rows | {prices['commodity'].nunique()} commodities | "
          f"{prices['date'].min()} -> {prices['date'].max()}")
    print(f"economic_indicators.csv: {len(econ)} months")


if __name__ == "__main__":
    main()
