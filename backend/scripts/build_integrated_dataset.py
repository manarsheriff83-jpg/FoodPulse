"""Rebuild the team's integrated dataset (Data Engineering, Part 1 of the notebook).

Same steps as "FoodPulse_Final version.ipynb", Part 1:
  1. WFP Food Prices in Egypt (Kaggle: mohamedramadan2040/wfp-food-prices-in-egypt)
  2. Daily USD/EGP 1990-2023 (Kaggle: mh0386/usd-to-egp)
     + monthly USD/EGP Sep 2023 - Dec 2025 (data/raw/usd_egp_exchange_rates_sep2023_dec2025.csv)
  3. merge_asof (backward) on date -> exchange_rate for every price row
  4. admin1 / admin2 nulls filled with "Unknown"

Outputs (data/raw/):
  integrated_dataset.csv       same as the notebook's deliverable
  exchange_rates_monthly.csv   monthly average USD/EGP for every month (used by the importer)

Usage:
    python scripts/build_integrated_dataset.py                 # downloads from Kaggle (needs kagglehub)
    python scripts/build_integrated_dataset.py --wfp path/to/wfp_food_prices_egy.csv \
        --fx-daily "path/to/USD_EGP Historical Data1.csv"
Then:
    python scripts/import_team_dataset.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


def kaggle_file(dataset: str, filename: str) -> Path:
    import kagglehub  # optional dependency, only needed when paths are not given

    return Path(kagglehub.dataset_download(dataset)) / filename


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wfp", type=Path, help="wfp_food_prices_egy.csv")
    ap.add_argument("--fx-daily", type=Path, help="USD_EGP Historical Data1.csv")
    ap.add_argument("--fx-monthly", type=Path, default=RAW / "usd_egp_exchange_rates_sep2023_dec2025.csv")
    ap.add_argument("--out", type=Path, default=RAW)
    args = ap.parse_args()

    wfp_path = args.wfp or kaggle_file("mohamedramadan2040/wfp-food-prices-in-egypt", "wfp_food_prices_egy.csv")
    fx_daily_path = args.fx_daily or kaggle_file("mh0386/usd-to-egp", "USD_EGP Historical Data1.csv")

    # A) WFP food prices. Row 0 is the HXL tag row (#date, #adm1+name, ...), dropped like in the notebook
    df = pd.read_csv(wfp_path).iloc[1:]

    # B) exchange rates: daily (to Aug 2023) + monthly BIS averages (Sep 2023 onwards)
    df2 = pd.read_csv(fx_daily_path).rename(columns={"Date": "date", "Price": "exchange_rate"})
    df2["date"] = pd.to_datetime(df2["date"])
    fx_m = pd.read_csv(args.fx_monthly).rename(columns={"month": "date", "usd_egp_monthly_avg": "exchange_rate"})
    fx_m["date"] = pd.to_datetime(fx_m["date"])
    all_fx = (pd.concat([df2[["date", "exchange_rate"]], fx_m[["date", "exchange_rate"]]], ignore_index=True)
                .sort_values("date")
                .drop_duplicates(subset="date", keep="last"))

    # 3) merge: each price gets the latest known exchange rate on or before its date
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    m_df = pd.merge_asof(df, all_fx, on="date", direction="backward")
    m_df = m_df.astype({
        "admin1": "string", "admin2": "string", "market": "string", "market_id": "int64",
        "latitude": "float", "longitude": "float", "category": "string", "commodity": "string",
        "commodity_id": "int64", "unit": "string", "priceflag": "string", "pricetype": "string",
        "currency": "string", "price": "float", "exchange_rate": "float", "usdprice": "float",
    })
    m_df = m_df.fillna({"admin1": "Unknown", "admin2": "Unknown"})

    monthly_fx = (all_fx.assign(date=all_fx["date"].dt.to_period("M").dt.to_timestamp())
                        .groupby("date", as_index=False)["exchange_rate"].mean())

    args.out.mkdir(parents=True, exist_ok=True)
    m_df.to_csv(args.out / "integrated_dataset.csv", index=False)
    monthly_fx.to_csv(args.out / "exchange_rates_monthly.csv", index=False)
    print(f"integrated_dataset.csv: {m_df.shape} | {m_df['date'].min().date()} -> {m_df['date'].max().date()}")
    print(f"duplicates: {m_df.duplicated().sum()} | nulls: {m_df.isna().sum()[lambda s: s > 0].to_dict()}")
    print(f"exchange_rates_monthly.csv: {len(monthly_fx)} months "
          f"({monthly_fx['date'].min().date()} -> {monthly_fx['date'].max().date()})")


if __name__ == "__main__":
    main()
