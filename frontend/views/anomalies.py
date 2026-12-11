"""Anomalies: sudden or unusual monthly price changes flagged by the anomaly model."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import api, ui

ui.page("Anomaly detection", "Sudden or unusual monthly price changes")

f1, f2 = st.columns([1, 2])
with f1:
    country = ui.country_select()
comms = [c["name"] for c in ui.guard(lambda: api.commodities(country), "commodities") or []]
with f2:
    pick = st.selectbox("Commodity", ["All commodities"] + comms)
commodity = None if pick == "All commodities" else pick

res = ui.guard(lambda: api.anomalies(country, commodity, limit=500), "anomalies")
if res is None:
    st.stop()
items = pd.DataFrame(res["items"])

k1, k2, k3, k4 = st.columns(4)
k1.metric("Monthly changes checked", f"{res['total_checked']:,}")
k2.metric("Anomalies found", f"{res['total_anomalies']:,}")
k3.metric("Anomaly rate", f"{res['total_anomalies'] / res['total_checked'] * 100:.1f}%" if res["total_checked"] else "—")
k4.metric("Commodities affected", items["commodity"].nunique() if not items.empty else 0)

if items.empty:
    st.success("No anomalies for these filters.", icon="✅")
    st.stop()

with st.container(border=True):
    st.subheader("Detected anomalies")
    st.caption("Sorted by anomaly score (higher = more unusual). Select a row to see it on the chart.")
    items["date"] = pd.to_datetime(items["date"])
    table = items[["date", "commodity", "market", "price_lag_1", "price", "change_pct", "score"]]
    event = st.dataframe(
        table, hide_index=True, width="stretch", height=320,
        on_select="rerun", selection_mode="single-row",
        column_config={
            "date": st.column_config.DateColumn("Month", format="MMM YYYY"),
            "commodity": "Commodity", "market": "Market",
            "price_lag_1": st.column_config.NumberColumn("Previous price", format="%.2f"),
            "price": st.column_config.NumberColumn("Price", format="%.2f"),
            "change_pct": st.column_config.NumberColumn("Change", format="%+.1f%%"),
            "score": st.column_config.NumberColumn("Score", format="%.3f"),
        })
    rows = event.selection.rows if event and event.selection else []
    sel = items.iloc[rows[0]] if rows else items.iloc[0]

with st.container(border=True):
    st.subheader(f"{sel['commodity']} · {sel['market']}")
    st.caption("Monthly price with the flagged months marked")
    s = ui.guard(lambda: api.anomalies(country, sel["commodity"], sel["market"], limit=500,
                                       include_series=True), "the series")
    if s and s.get("series"):
        ser = pd.DataFrame(s["series"])
        ser["date"] = pd.to_datetime(ser["date"])
        full = ser.set_index("date")["price"].reindex(pd.date_range(ser["date"].min(), ser["date"].max(), freq="MS"))
        flagged = ser[ser["is_anomaly"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=full.index, y=full.values, mode="lines", name="Price",
                                 line=dict(color=ui.BLUE, width=2), connectgaps=True,
                                 hovertemplate="%{x|%b %Y}: %{y:,.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=flagged["date"], y=flagged["price"], mode="markers", name="Anomaly",
                                 marker=dict(color=ui.RED, size=11, line=dict(color="white", width=2)),
                                 hovertemplate="%{x|%b %Y}: %{y:,.2f} (anomaly)<extra></extra>"))
        chosen = ser[ser["date"] == sel["date"]]
        if not chosen.empty:
            fig.add_trace(go.Scatter(x=chosen["date"], y=chosen["price"], mode="markers", name="Selected",
                                     marker=dict(color="rgba(0,0,0,0)", size=20, line=dict(color=ui.TEXT, width=2)),
                                     hoverinfo="skip"))
        ui.show(ui.style(fig, height=380))
