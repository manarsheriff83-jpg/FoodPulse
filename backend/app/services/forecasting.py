"""Real-time forecasting: recursive multi-month prediction from the price history."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..ml.features import add_series_features, trend_label
from ..ml.registry import registry
from .data import fresh_cutoff

CONTEXT = ["inflation_rate", "exchange_rate", "fx_change_1", "avg_temp", "rainfall_mm"]


def _future_context(hist: pd.DataFrame, when: pd.Timestamp) -> dict:
    """Economic: carry the last known value. Weather: same month in the latest year available."""
    ctx = {}
    for col in ("inflation_rate", "exchange_rate"):
        s = hist[col].dropna() if col in hist else pd.Series(dtype=float)
        ctx[col] = float(s.iloc[-1]) if len(s) else np.nan
    same_month = hist[hist["date"].dt.month == when.month]
    for col in ("avg_temp", "rainfall_mm"):
        s = same_month[col].dropna() if col in same_month else pd.Series(dtype=float)
        ctx[col] = float(s.iloc[-1]) if len(s) else np.nan
    return ctx


def forecast(hist: pd.DataFrame, horizon: int) -> list[dict]:
    """hist: one commodity x market series with context columns, sorted by date."""
    hist = hist.sort_values("date").reset_index(drop=True)
    work = hist.copy()
    mape = registry.get("price_model").meta.get("metrics", {}).get("mape") or 10.0
    # Guardrail for recursive forecasting: errors compound step after step, so each
    # monthly move is clipped to the series' typical range. Median/MAD is used instead of
    # mean/std so that rare shocks (e.g. a devaluation) in the history don't widen the range.
    # (only month-to-month changes: a change across a gap of missing months is not one month's move)
    monthly = hist.set_index("date")["price"].astype(float)
    monthly = monthly.reindex(pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS"))
    rets = np.log(monthly).diff().dropna().tail(36)
    if len(rets) > 3:
        med = float(rets.median())
        spread = max(float((rets - med).abs().median()) * 1.4826, 0.01)
    else:
        med, spread = 0.0, 0.1
    lo, hi = med - 2.5 * spread, med + 2.5 * spread
    out = []
    for step in range(1, horizon + 1):
        feats = add_series_features(work.copy())
        last = feats.iloc[[-1]]
        raw_price = float(registry.predict_next_price(last)[0])
        prev_price = float(work["price"].iloc[-1])
        next_price = prev_price * float(np.exp(np.clip(np.log(max(raw_price, 1e-9) / prev_price), lo, hi)))
        next_date = work["date"].iloc[-1] + pd.DateOffset(months=1)
        band = next_price * mape / 100 * np.sqrt(step)
        out.append({
            "date": next_date.strftime("%Y-%m-%d"),
            "price": round(next_price, 2),
            "lower": round(max(next_price - band, 0), 2),
            "upper": round(next_price + band, 2),
        })
        new_row = work.iloc[-1].copy()
        new_row["date"] = next_date
        new_row["price"] = next_price
        prev_fx = pd.to_numeric(new_row.get("exchange_rate"), errors="coerce")
        for k, v in _future_context(hist, next_date).items():
            new_row[k] = v
        new_row["fx_change_1"] = new_row["exchange_rate"] - prev_fx  # 0 while the rate is carried forward
        work = pd.concat([work, new_row.to_frame().T], ignore_index=True)
        work["date"] = pd.to_datetime(work["date"])
        work["price"] = work["price"].astype(float)
        for col in CONTEXT:
            if col in work:
                work[col] = pd.to_numeric(work[col], errors="coerce")
    return out


def latest_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Trend prediction for the latest month of every commodity x market series
    that is still being tracked (has recent data)."""
    feats = add_series_features(df)
    latest = feats.groupby(["commodity", "market"]).tail(1)
    latest = latest[latest["date"] >= fresh_cutoff(df)].dropna(subset=["price_lag_1"])
    labels, probs = registry.predict_trend(latest)
    latest = latest.assign(trend=labels)
    if probs:
        latest = latest.assign(confidence=[max(p.values()) for p in probs])
    # while the trend model is a placeholder, commodities covered by the team's price model
    # take their direction from that model's next-month forecast (same rule as /predict/price)
    price_m, trend_m = registry.models.get("price_model"), registry.models.get("trend_model")
    if price_m and price_m.meta.get("source") == "team" and (not trend_m or trend_m.meta.get("source") != "team"):
        covered = latest["commodity"].isin(price_m.commodities or latest["commodity"].unique())
        if covered.any():
            sub = latest[covered]
            change = (registry.predict_next_price(sub) / sub["price"].to_numpy(dtype=float) - 1) * 100
            threshold = trend_m.meta.get("threshold_pct", 2.0) if trend_m else 2.0
            latest.loc[covered, "trend"] = [trend_label(c, threshold) for c in change]
            if "confidence" in latest:
                latest.loc[covered, "confidence"] = np.nan
    return latest
