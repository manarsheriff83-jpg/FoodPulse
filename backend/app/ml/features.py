"""Feature engineering shared by training and serving.

Single source of truth: training scripts and the API both call these
functions, so a model always sees features computed the same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["commodity", "market", "country", "category"]
NUMERIC = [
    "month", "price", "price_lag_1", "price_lag_2", "price_lag_3",
    "pct_change_1", "pct_change_3",
    "rolling_mean_3", "rolling_std_3", "rolling_mean_6", "rolling_std_6", "zscore_6",
    "inflation_rate", "exchange_rate", "avg_temp", "rainfall_mm",
]
ALL_FEATURES = CATEGORICAL + NUMERIC
SERIES_KEYS = ["commodity", "market"]
# Also available to models (used by the team's Random Forest, see model_meta.json):
#   item        "Rice (KG)": commodity with its unit
#   next_year,  next_month: calendar year / month of the month being predicted (t+1)
#   fx_change_1 exchange rate at t minus exchange rate at t-1
EXTRA_FEATURES = ["item", "next_year", "next_month", "fx_change_1"]


def _calendar_features(g: pd.DataFrame) -> pd.DataFrame:
    """Features for one series, computed on a full monthly calendar.

    Real data has missing months, so "previous row" is not "previous month".
    The series is re-indexed to every month between its first and last date;
    missing months are NaN, so a lag or rolling window never jumps over a gap.
    """
    g = g.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    p = g["price"].reindex(pd.date_range(g.index.min(), g.index.max(), freq="MS"))
    f = pd.DataFrame(index=p.index)
    for k in (1, 2, 3):
        f[f"price_lag_{k}"] = p.shift(k)
    f["next_price"] = p.shift(-1)
    for w in (3, 6):
        roll = p.rolling(w, min_periods=2)
        f[f"rolling_mean_{w}"] = roll.mean()
        f[f"rolling_std_{w}"] = roll.std()
    return g.join(f).reset_index(names="date")


def add_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag / rolling features per (commodity, market) series.

    Expects columns: date, commodity, market, price (+ optional context columns).
    Dates are normalised to the first day of the month.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
    df = pd.concat([_calendar_features(g) for _, g in df.groupby(SERIES_KEYS, sort=False)],
                   ignore_index=True).sort_values(SERIES_KEYS + ["date"]).reset_index(drop=True)
    df["month"] = df["date"].dt.month
    df["pct_change_1"] = df["price"] / df["price_lag_1"] - 1
    df["pct_change_3"] = df["price"] / df["price_lag_3"] - 1
    df["zscore_6"] = (df["price"] - df["rolling_mean_6"]) / df["rolling_std_6"].replace(0, np.nan)
    for col in ("inflation_rate", "exchange_rate", "fx_change_1", "avg_temp", "rainfall_mm", "category", "country"):
        if col not in df:
            df[col] = np.nan
    nxt = df["date"] + pd.DateOffset(months=1)
    df["next_year"] = nxt.dt.year
    df["next_month"] = nxt.dt.month
    df["item"] = (df["commodity"] + " (" + df["unit"].astype(str) + ")") if "unit" in df else df["commodity"]
    # columns that are empty in the data (e.g. no CPI) arrive as None objects: make them numeric NaN
    df[NUMERIC + ["fx_change_1"]] = df[NUMERIC + ["fx_change_1"]].apply(pd.to_numeric, errors="coerce")
    return df


def add_targets(df: pd.DataFrame, threshold_pct: float = 2.0) -> pd.DataFrame:
    """Targets for training: next calendar month's log return and trend class."""
    nxt = df["next_price"]
    df["target_log_return"] = np.log(nxt / df["price"])
    change = (nxt / df["price"] - 1) * 100
    df["target_trend"] = np.where(change > threshold_pct, "up",
                                  np.where(change < -threshold_pct, "down", "stable"))
    df.loc[nxt.isna(), "target_trend"] = None
    return df


def trend_label(pct_change: float, threshold_pct: float = 2.0) -> str:
    if pct_change > threshold_pct:
        return "up"
    if pct_change < -threshold_pct:
        return "down"
    return "stable"
