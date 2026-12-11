"""Dashboard: headline numbers, biggest price changes, next-month signals, latest prices."""
import pandas as pd
import streamlit as st

from core import api, ui

ui.page("Market overview", "Latest food price movements and model signals")
country = ui.country_select()

s = ui.guard(lambda: api.summary(country), "the summary")
if s is None:
    st.stop()

# ---- headline numbers ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Food basket, 12 months", ui.pct(s["yoy_change_pct"]),
          help="Average 12-month price change of the commodities still tracked (equal weight).")
c2.metric("Food basket, last month", ui.pct(s["mom_change_pct"]),
          help="Average month-over-month price change of the commodities still tracked.")
if s.get("exchange_rate") is not None:
    c3.metric("USD / EGP", ui.num(s["exchange_rate"]),
              delta=f"{ui.pct(s['exchange_rate_yoy_pct'])} over 12 months", delta_color="inverse")
else:
    c3.metric("Inflation", ui.pct(s.get("latest_inflation")))
anom = ui.guard(lambda: api.anomalies(country, limit=1), "anomalies")
c4.metric("Anomalies detected", f"{anom['total_anomalies']:,}" if anom else "—",
          help=f"Out of {anom['total_checked']:,} monthly price changes checked" if anom else None)
st.caption(f"Data: {ui.month(s['first_date'])} → {ui.month(s['latest_date'])} · "
           f"{s['observations']:,} prices · {s['fresh_commodities']} of {s['commodities']} commodities still tracked")

left, right = st.columns([1, 1])

# ---- biggest changes ----
with left, st.container(border=True):
    st.subheader("Biggest price changes")
    movers = ui.guard(lambda: api.top_movers(country, months=12, limit=50), "price changes")
    if movers and movers["all"]:
        df = pd.DataFrame(movers["all"])
        df["label"] = df["commodity"]
        st.caption(f"Change over the last 12 months, up to {ui.month(movers.get('to'))} · "
                   "red ▲ = more expensive, blue ▼ = cheaper")
        fig = ui.delta_bars(df, "label", "change_pct",
                            hover="%{y}: %{x:+.1f}%<br>%{customdata[0]:.2f} → %{customdata[1]:.2f}<extra></extra>")
        fig.data[0].customdata = df.sort_values("change_pct")[["price_then", "price_now"]].to_numpy()
        ui.show(fig)
    elif movers is not None:
        st.info("Not enough recent data to compare prices over 12 months.")

# ---- next-month signals ----
with right, st.container(border=True):
    st.subheader("Next-month trend signals")
    st.caption("Predicted direction for every commodity still tracked")
    tr = ui.guard(lambda: api.trends(country), "trend signals")
    if tr and tr["items"]:
        counts = tr["counts"]
        a, b, c = st.columns(3)
        a.metric("▲ Up", counts.get("up", 0))
        b.metric("● Stable", counts.get("stable", 0))
        c.metric("▼ Down", counts.get("down", 0))
        t = pd.DataFrame(tr["items"])
        t["Trend"] = t["trend"].map(ui.trend_label)
        t["Last month"] = t["pct_change_1"].map(ui.pct)
        t["Confidence"] = pd.to_numeric(t.get("confidence", pd.Series(dtype=float)), errors="coerce")
        st.dataframe(
            t[["commodity", "Last month", "Trend", "Confidence"]],
            hide_index=True, width="stretch", height=300,
            column_config={
                "commodity": st.column_config.TextColumn("Commodity"),
                "Last month": st.column_config.TextColumn("Last month", width="small"),
                "Trend": st.column_config.TextColumn("Trend", width="small"),
                "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1,
                                                              format="percent"),
            })
        st.caption("Confidence is empty where the direction comes from the price forecast itself.")
    elif tr is not None:
        st.info("No commodity has enough recent data for a trend signal.")

# ---- latest prices ----
with st.container(border=True):
    st.subheader("Latest prices")
    latest = ui.guard(lambda: api.latest_prices(country), "latest prices")
    if latest:
        lp = pd.DataFrame(latest)
        lp["Status"] = lp["is_fresh"].map(lambda f: "Tracked" if f else "Not tracked since")
        lp["Last price"] = pd.to_datetime(lp["date"])
        lp["change_pct"] = lp["change_pct"].map(ui.pct)
        only_tracked = st.toggle("Only commodities still tracked", value=False)
        if only_tracked:
            lp = lp[lp["is_fresh"]]
        st.dataframe(
            lp[["commodity", "category", "price", "unit", "currency", "change_pct", "Last price", "Status"]],
            hide_index=True, width="stretch",
            column_config={
                "commodity": "Commodity", "category": "Category", "unit": "Unit", "currency": "Currency",
                "price": st.column_config.NumberColumn("Price", format="%.2f"),
                "change_pct": st.column_config.TextColumn("Change vs previous month"),
                "Last price": st.column_config.DateColumn("Date", format="MMM YYYY"),
            })
        st.caption("Change is empty when the previous month has no price (the data has gaps).")
