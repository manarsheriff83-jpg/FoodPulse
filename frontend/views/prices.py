"""Price Explorer: the price history of one commodity, with monthly changes and the raw data."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import api, ui

ui.page("Price explorer", "Historical prices by commodity and market")

f1, f2, f3, f4 = st.columns([1, 1.3, 1.2, 1.2])
with f1:
    country = ui.country_select()
comms = ui.guard(lambda: api.commodities(country), "commodities") or []
if not comms:
    st.stop()
names = [c["name"] for c in comms]
with f2:
    commodity = st.selectbox("Commodity", names, index=ui.remember("commodity", names, "Rice"))
    ui.store("commodity", commodity)
mkts = [m["name"] for m in ui.guard(lambda: api.markets(country), "markets") or []]
with f3:
    market = st.selectbox("Market", ["All markets (average)"] + mkts)
    market = None if market.startswith("All markets") else market
with f4:
    currency = st.radio("Currency", ["Local (EGP)", "US dollar"], horizontal=True)

data = ui.guard(lambda: api.price_series(commodity, market, country), "the price history")
if not data:
    st.stop()
df = pd.DataFrame(data["series"])
df["date"] = pd.to_datetime(df["date"])
first, last = df["date"].min().date(), df["date"].max().date()
if first < last:
    start, end = st.slider("Period", min_value=first, max_value=last, value=(first, last), format="MMM YYYY")
    df = df[(df["date"].dt.date >= start) & (df["date"].dt.date <= end)]
if df.empty:
    st.info("No prices in this period.")
    st.stop()

usd = currency == "US dollar"
col, unit_cur = ("usd_price", "USD") if usd else ("price", data["currency"])
unit = f"{unit_cur} / {data['unit']}"
values = df[col].dropna()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Latest", ui.num(values.iloc[-1]) if len(values) else "—", help=unit)
m2.metric("Average", ui.num(values.mean()))
m3.metric("Minimum – maximum", f"{ui.num(values.min())} – {ui.num(values.max())}")
change = (values.iloc[-1] / values.iloc[0] - 1) * 100 if len(values) > 1 else None
m4.metric("Change over the period", f"{ui.arrow(change)} {ui.pct(change)}",
          help=f"{ui.month(df['date'].iloc[0])} → {ui.month(df['date'].iloc[-1])}")

with st.container(border=True):
    where = market or "all markets (average)"
    st.subheader(f"{commodity} · {where}")
    st.caption(f"Monthly price, {unit}. The line joins across months without a price.")
    full = df.set_index("date")[col].reindex(pd.date_range(df["date"].min(), df["date"].max(), freq="MS"))
    fig = go.Figure(go.Scatter(x=full.index, y=full.values, mode="lines", name=commodity,
                               line=dict(color=ui.BLUE, width=2), connectgaps=True,
                               hovertemplate=f"%{{x|%b %Y}}: %{{y:,.2f}} {unit}<extra></extra>"))
    fig.update_layout(hovermode="x")
    ui.show(ui.style(fig, height=400, y_title=unit, legend=False))

with st.container(border=True):
    st.subheader("Month-over-month change")
    st.caption("Only between consecutive months · red ▲ = up, blue ▼ = down")
    ch = df.dropna(subset=["change_pct"]) if not usd else df.assign(
        change_pct=(df["usd_price"].pct_change() * 100).where(df["date"].diff().dt.days <= 31)
    ).dropna(subset=["change_pct"])
    if ch.empty:
        st.info("No consecutive months to compare in this period.")
    else:
        bars = go.Figure(go.Bar(
            x=ch["date"], y=ch["change_pct"], marker=dict(
                color=[ui.RED if v > 0 else ui.DOWN for v in ch["change_pct"]], cornerradius=2),
            hovertemplate="%{x|%b %Y}: %{y:+.1f}%<extra></extra>"))
        bars.update_yaxes(ticksuffix="%")
        ui.show(ui.style(bars, height=280, legend=False))

with st.expander("Data table"):
    table = df[["date", "price", "usd_price", "change_pct"]].rename(columns={
        "date": "Month", "price": f"Price ({data['currency']})", "usd_price": "Price (USD)",
        "change_pct": "Change vs previous month (%)"})
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Month": st.column_config.DateColumn(format="MMM YYYY")})
    st.download_button("Download CSV", table.to_csv(index=False).encode("utf-8"),
                       file_name=f"foodpulse_{commodity}.csv".replace(" ", "_"), mime="text/csv")
