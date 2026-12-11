"""Analytics computed from the price DataFrame (pandas).

Commodities are sold in different units (KG, litre, 800 g bottle, piece...) and are not
all tracked over the same months, so raw prices are never averaged across commodities.
Changes are computed per commodity first, then combined.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import fresh_cutoff


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return v


def records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict("records")]


def monthly_by_commodity(df: pd.DataFrame) -> pd.DataFrame:
    """Wide table: one column per commodity, one row per calendar month (mean across markets)."""
    wide = df.groupby(["date", "commodity"])["price"].mean().unstack("commodity").sort_index()
    return wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="MS"))


def _change_since(series: pd.Series, months: int, tolerance: int = 1) -> tuple[float, pd.Timestamp, pd.Timestamp] | None:
    """% change from ~`months` before the last observation to the last observation.

    Uses the nearest observation within ±tolerance months of the reference date
    (real data has gaps). Returns (change %, from date, to date) or None.
    """
    s = series.dropna()
    if s.empty:
        return None
    end = s.index[-1]
    ref = end - pd.DateOffset(months=months)
    window = s[(s.index >= ref - pd.DateOffset(months=tolerance)) & (s.index <= ref + pd.DateOffset(months=tolerance))]
    if window.empty:
        return None
    start = min(window.index, key=lambda d: abs((d - ref).days))
    return float(s[end] / s[start] * 100 - 100), start, end


def basket_change(df: pd.DataFrame, months: int) -> float | None:
    """Average % change of the commodities that are still tracked (equal weight)."""
    wide = monthly_by_commodity(df)
    cutoff = fresh_cutoff(df)
    changes = []
    for col in wide.columns:
        s = wide[col].dropna()
        if s.empty or s.index[-1] < cutoff:
            continue
        r = _change_since(s, months)
        if r:
            changes.append(r[0])
    return float(np.mean(changes)) if changes else None


def summary(df: pd.DataFrame, econ: pd.DataFrame | None = None) -> dict:
    latest = df["date"].max()
    cutoff = fresh_cutoff(df)
    last_by_commodity = df.groupby("commodity")["date"].max()
    out = {
        "latest_date": latest.strftime("%Y-%m-%d"),
        "first_date": df["date"].min().strftime("%Y-%m-%d"),
        "observations": int(len(df)),
        "commodities": int(df["commodity"].nunique()),
        "fresh_commodities": int((last_by_commodity >= cutoff).sum()),
        "markets": int(df["market"].nunique()),
        "countries": int(df["country"].nunique()),
        "mom_change_pct": _clean(basket_change(df, 1)),
        "yoy_change_pct": _clean(basket_change(df, 12)),
        "latest_inflation": None,
        "exchange_rate": None,
        "exchange_rate_yoy_pct": None,
    }
    if "inflation_rate" in df:
        infl = pd.to_numeric(df.loc[df["date"] == latest, "inflation_rate"], errors="coerce").mean()
        out["latest_inflation"] = _clean(infl)
    if econ is not None and not econ.empty and econ["country"].nunique() == 1:
        fx = econ.set_index("date")["exchange_rate"].dropna()
        fx = fx[fx.index <= latest]
        if len(fx):
            out["exchange_rate"] = _clean(fx.iloc[-1])
            r = _change_since(fx, 12)
            out["exchange_rate_yoy_pct"] = _clean(r[0]) if r else None
    return out


def top_movers(df: pd.DataFrame, months: int = 12, limit: int = 5) -> dict:
    """Biggest % changes over the last `months`, each commodity measured up to its own last price.
    Commodities that are no longer tracked are left out."""
    wide = monthly_by_commodity(df)
    cutoff = fresh_cutoff(df)
    units = df.groupby("commodity")["unit"].first()
    rows = []
    for col in wide.columns:
        s = wide[col].dropna()
        if s.empty or s.index[-1] < cutoff:
            continue
        r = _change_since(s, months)
        if r:
            change, start, end = r
            rows.append({"commodity": col, "unit": units.get(col), "change_pct": change,
                         "price_now": s[end], "price_then": s[start], "from": start, "to": end})
    out = pd.DataFrame(rows)
    if out.empty:
        return {"months": months, "risers": [], "fallers": [], "all": []}
    out = out.sort_values("change_pct", ascending=False)
    return {
        "months": months,
        "to": out["to"].max().strftime("%Y-%m-%d"),
        "risers": records(out[out["change_pct"] > 0].head(limit)),
        "fallers": records(out[out["change_pct"] < 0].tail(limit).iloc[::-1]),
        "all": records(out),
    }


def monthly_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Month-to-month % changes per series, only between consecutive months."""
    d = df.sort_values("date").copy()
    keys = ["market", "commodity"]
    d["gap_days"] = d.groupby(keys)["date"].diff().dt.days
    d["ret"] = d.groupby(keys)["price"].pct_change().where(d["gap_days"] <= 31)
    return d.dropna(subset=["ret"])


def volatility(df: pd.DataFrame, group_by: str = "commodity") -> list[dict]:
    """Std. dev. of month-to-month % change, grouped by commodity, category or market."""
    d = monthly_returns(df)
    keys = {"market": ["market", "country"], "category": ["category"], "commodity": ["commodity", "category"]}[group_by]
    out = (d.groupby(keys)["ret"]
             .agg(volatility="std", avg_monthly_change="mean", observations="count")
             .reset_index())
    out = out[out["observations"] >= 12]
    out["volatility"] *= 100
    out["avg_monthly_change"] *= 100
    return records(out.sort_values("volatility", ascending=False))


def correlation(df: pd.DataFrame, econ: pd.DataFrame | None, window: int = 12) -> dict:
    """Correlation between food price changes and economic / weather drivers.

    Price change = average over commodities of each commodity's own % change over
    `window` months (composition-robust). Exchange rate is also used as a % change over
    `window` months. Inflation, temperature and rainfall are used as levels.
    Drivers with no data are left out.
    """
    wide = monthly_by_commodity(df)
    monthly = pd.DataFrame({"price_change": (wide.pct_change(window, fill_method=None) * 100).mean(axis=1)})

    if econ is not None and not econ.empty:
        e = econ.groupby("date")[["exchange_rate", "inflation_rate"]].mean()
        e = e.apply(pd.to_numeric, errors="coerce")
        e = e.reindex(pd.date_range(min(e.index.min(), monthly.index.min()), monthly.index.max(), freq="MS"))
        monthly["exchange_rate_change"] = (e["exchange_rate"].pct_change(window, fill_method=None) * 100).reindex(monthly.index)
        monthly["inflation_rate"] = e["inflation_rate"].reindex(monthly.index)
    for col in ("avg_temp", "rainfall_mm"):
        if col in df:
            monthly[col] = pd.to_numeric(df[col], errors="coerce").groupby(df["date"]).mean().reindex(monthly.index)

    monthly = monthly.loc[:, monthly.notna().sum() >= 12]   # drop drivers without data
    variables = list(monthly.columns)
    corr = monthly.corr(min_periods=12)
    return {
        "window_months": window,
        "variables": variables,
        "matrix": [[_clean(v) for v in row] for row in corr.to_numpy()],
        "with_price": {v: _clean(corr.at["price_change", v]) for v in variables if v != "price_change"},
        "observations": int(monthly.dropna().shape[0]),
        "series": records(monthly.reset_index(names="date").dropna(subset=["price_change"])),
    }


def seasonality(df: pd.DataFrame) -> list[dict]:
    """Average % deviation of each month from its yearly mean (removes inflation between years).
    Only years with at least 6 months of data are used."""
    d = df.copy()
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    grp = d.groupby(["commodity", "market", "year"])["price"]
    d = d[grp.transform("size") >= 6].copy()
    if d.empty:
        return []
    d["ratio"] = d["price"] / d.groupby(["commodity", "market", "year"])["price"].transform("mean") * 100 - 100
    out = d.groupby("month")["ratio"].agg(["mean", "std", "count"]).reset_index()
    out.columns = ["month", "avg_deviation_pct", "std", "observations"]
    return records(out)


def currency_view(df: pd.DataFrame) -> dict:
    """One commodity's price in EGP vs in USD, both indexed to 100 at the first month.

    Shows whether a price rise in local currency is real or just the currency losing value.
    """
    s = df.groupby("date")[["price", "usd_price"]].mean().sort_index().dropna()
    if s.empty:
        return {"series": []}
    base = s.iloc[0]
    out = pd.DataFrame({
        "date": s.index,
        "local_index": s["price"] / base["price"] * 100,
        "usd_index": s["usd_price"] / base["usd_price"] * 100,
        "price": s["price"],
        "usd_price": s["usd_price"],
    })
    return {
        "base_date": s.index[0].strftime("%Y-%m-%d"),
        "local_change_pct": _clean(out["local_index"].iloc[-1] - 100),
        "usd_change_pct": _clean(out["usd_index"].iloc[-1] - 100),
        "series": records(out),
    }


def compare_markets(df: pd.DataFrame) -> dict:
    latest = df["date"].max()
    series = df.groupby(["market", "date"], as_index=False)["price"].mean()
    last = df[df["date"] == latest].groupby(["market", "country"], as_index=False)["price"].mean()
    return {
        "latest_date": latest.strftime("%Y-%m-%d"),
        "latest": records(last.sort_values("price", ascending=False)),
        "series": {m: records(g[["date", "price"]]) for m, g in series.groupby("market")},
    }
