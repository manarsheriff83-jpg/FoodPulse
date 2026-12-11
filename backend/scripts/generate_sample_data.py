"""Generate SAMPLE (synthetic) datasets that follow the agreed data contract.

Useful for testing the platform with several countries, markets and weather data
(the real dataset covers one national series in Egypt). Writes to data/sample/,
never to data/processed/.

Usage:
    python scripts/generate_sample_data.py
    DATA_DIR=../data/sample python scripts/seed_db.py     # load the sample instead of the real data
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "sample"  # never overwrites the real data in data/processed
RNG = np.random.default_rng(42)

START, END = "2019-01-01", "2026-10-01"
DATES = pd.date_range(START, END, freq="MS")

# country -> (iso3, currency, base usd rate, yearly inflation baseline %, devaluation events {date: factor})
COUNTRIES = {
    "Egypt": ("EGY", "EGP", 16.8, 9.0, {"2022-03-01": 1.25, "2023-01-01": 1.30, "2024-03-01": 1.55}),
    "Jordan": ("JOR", "JOD", 0.709, 2.5, {}),
    "Sudan": ("SDN", "SDG", 45.0, 60.0, {"2021-02-01": 6.0, "2023-06-01": 1.8}),
}

MARKETS = {
    "Egypt": [("Cairo", "Cairo", 30.04, 31.24), ("Alexandria", "Alexandria", 31.20, 29.92),
              ("Asyut", "Asyut", 27.18, 31.18), ("Aswan", "Aswan", 24.09, 32.90)],
    "Jordan": [("Amman", "Amman", 31.95, 35.93), ("Irbid", "Irbid", 32.56, 35.85),
               ("Zarqa", "Zarqa", 32.07, 36.09)],
    "Sudan": [("Khartoum", "Khartoum", 15.50, 32.56), ("Kassala", "Kassala", 15.45, 36.40),
              ("El Obeid", "North Kordofan", 13.18, 30.22)],
}

# commodity -> (category, unit, base usd price, seasonal amplitude, is_crop)
COMMODITIES = {
    "Bread": ("cereals and tubers", "KG", 0.60, 0.00, False),
    "Rice": ("cereals and tubers", "KG", 0.95, 0.03, True),
    "Wheat flour": ("cereals and tubers", "KG", 0.55, 0.04, True),
    "Potatoes": ("cereals and tubers", "KG", 0.45, 0.15, True),
    "Lentils": ("pulses and nuts", "KG", 1.40, 0.04, True),
    "Sugar": ("miscellaneous food", "KG", 0.80, 0.02, False),
    "Oil (vegetable)": ("oil and fats", "L", 1.60, 0.02, False),
    "Tomatoes": ("vegetables and fruits", "KG", 0.50, 0.30, True),
    "Onions": ("vegetables and fruits", "KG", 0.40, 0.20, True),
    "Eggs": ("meat, fish and eggs", "Dozen", 1.50, 0.05, False),
    "Meat (chicken)": ("meat, fish and eggs", "KG", 2.80, 0.04, False),
    "Milk": ("milk and dairy", "L", 0.75, 0.03, False),
}

# region climate: (mean temp C, temp amplitude, mean monthly rain mm, rainy months)
CLIMATE = {
    "Egypt": (23.0, 7.0, 2.0, [11, 12, 1, 2]),
    "Jordan": (18.0, 8.0, 25.0, [11, 12, 1, 2, 3]),
    "Sudan": (30.0, 4.0, 40.0, [6, 7, 8, 9]),
}


def economic_series(country: str) -> pd.DataFrame:
    iso3, currency, rate0, infl, devals = COUNTRIES[country]
    rate = rate0
    cpi = 100.0
    rows = []
    for d in DATES:
        key = d.strftime("%Y-%m-%d")
        if key in devals:
            rate *= devals[key]
        rate *= 1 + RNG.normal(infl / 1200 * 0.6, 0.004)
        monthly_infl = infl / 1200 + (0.02 if key in devals else 0) + RNG.normal(0, 0.003)
        cpi *= 1 + max(monthly_infl, -0.01)
        rows.append({"date": d, "country": country, "iso3": iso3, "currency": currency,
                     "exchange_rate": round(rate, 4), "cpi": round(cpi, 2)})
    df = pd.DataFrame(rows)
    df["inflation_rate"] = (df["cpi"].pct_change(12) * 100).round(2)
    df["inflation_rate"] = df["inflation_rate"].fillna(infl)
    return df


def weather_series(country: str) -> pd.DataFrame:
    t_mean, t_amp, rain, rainy = CLIMATE[country]
    rows = []
    for _, region, *_ in MARKETS[country]:
        offset = RNG.normal(0, 1.5)
        for d in DATES:
            temp = t_mean + offset + t_amp * np.sin((d.month - 4) / 12 * 2 * np.pi) + RNG.normal(0, 1.0)
            r = rain * (4 if d.month in rainy else 0.2) * RNG.lognormal(0, 0.5)
            rows.append({"date": d, "country": country, "admin1": region,
                         "avg_temp": round(temp, 1), "rainfall_mm": round(r, 1)})
    return pd.DataFrame(rows)


def price_series(country: str, econ: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rates = econ.set_index("date")["exchange_rate"]
    cpi = econ.set_index("date")["cpi"] / 100
    currency = COUNTRIES[country][1]
    for market, region, lat, lon in MARKETS[country]:
        w = weather[weather["admin1"] == region].set_index("date")
        m_factor = RNG.uniform(0.9, 1.12)
        for commodity, (category, unit, base, season, crop) in COMMODITIES.items():
            drift = 1.0
            for d in DATES:
                drift *= 1 + RNG.normal(0.0005, 0.012)
                seasonal = 1 + season * np.sin((d.month - 2) / 12 * 2 * np.pi)
                weather_eff = 1.0
                if crop:
                    # heat and drought push crop prices up a little
                    weather_eff += 0.004 * (w.at[d, "avg_temp"] - 25) - 0.0004 * (w.at[d, "rainfall_mm"] - 20)
                usd = base * m_factor * drift * seasonal * weather_eff * RNG.normal(1, 0.025)
                # local price follows CPI with partial pass-through of the exchange rate
                local = usd * rates[d] ** 0.6 * (rates.iloc[0] ** 0.4) * cpi[d] ** 0.5
                if RNG.random() < 0.006:  # rare price shock -> anomaly
                    local *= RNG.choice([1.6, 1.8, 0.55])
                local = round(float(local), 2)
                if RNG.random() < 0.01:  # sparse missing months, like real WFP data
                    continue
                rows.append({
                    "date": d, "country": country, "admin1": region, "market": market,
                    "latitude": lat, "longitude": lon, "category": category,
                    "commodity": commodity, "unit": unit, "currency": currency,
                    "pricetype": "Retail", "price": local,
                    "usdprice": round(local / rates[d], 4),
                })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    econ_all, weather_all, prices_all = [], [], []
    for country in COUNTRIES:
        econ = economic_series(country)
        weather = weather_series(country)
        prices = price_series(country, econ, weather)
        econ_all.append(econ)
        weather_all.append(weather)
        prices_all.append(prices)

    def save(frames: list[pd.DataFrame], name: str) -> None:
        df = pd.concat(frames, ignore_index=True)
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df.to_csv(OUT / name, index=False)
        print(f"{name}: {len(df):,} rows")

    save(prices_all, "food_prices.csv")
    save(econ_all, "economic_indicators.csv")
    save(weather_all, "weather.csv")


if __name__ == "__main__":
    main()
