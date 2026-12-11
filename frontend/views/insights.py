"""Insights: what drives food prices (the US dollar, seasons) and which prices move the most."""
import calendar

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import api, ui

ui.page("Insights", "What drives food prices?")

names = [c["name"] for c in ui.guard(api.countries, "countries") or []]
if not names:
    st.stop()
f1, f2 = st.columns([1, 2])
with f1:
    country = st.selectbox("Country", names, help="Insights are computed for one country at a time")
comms = [c["name"] for c in ui.guard(lambda: api.commodities(country), "commodities") or []]
with f2:
    commodity = st.selectbox("Commodity (seasonality and currency)", comms,
                             index=ui.remember("commodity", comms, "Rice"))
    ui.store("commodity", commodity)

LABELS = {"price_change": "Food prices", "exchange_rate_change": "USD/EGP",
          "inflation_rate": "Inflation", "avg_temp": "Temperature", "rainfall_mm": "Rainfall"}


def strength(r: float) -> str:
    a = abs(r)
    word = "very strong" if a >= 0.8 else "strong" if a >= 0.6 else "moderate" if a >= 0.4 else \
        "weak" if a >= 0.2 else "no clear"
    return f"{word} {'positive' if r > 0 else 'negative'}" if a >= 0.2 else "no clear link"


# ---- food prices vs the dollar ----
left, right = st.columns([1.4, 1])
with left, st.container(border=True):
    st.subheader("Food prices vs the US dollar")
    window = st.segmented_control("Change measured over", [12, 1], default=12,
                                  format_func=lambda w: f"{w} month{'s' if w > 1 else ''}") or 12
    corr = ui.guard(lambda: api.correlation(country, window), "the correlation")
    if corr and corr["series"]:
        s = pd.DataFrame(corr["series"])
        s["date"] = pd.to_datetime(s["date"])
        st.caption(f"Average {window}-month % change of food prices and of the USD/EGP rate")
        fig = go.Figure()
        for col, color in (("price_change", ui.BLUE), ("exchange_rate_change", ui.ORANGE)):
            if col in s:
                fig.add_trace(go.Scatter(x=s["date"], y=s[col], mode="lines", name=LABELS[col],
                                         line=dict(color=color, width=2),
                                         hovertemplate="%{y:+.1f}%<extra>" + LABELS[col] + "</extra>"))
        fig.update_layout(hovermode="x unified")
        fig.update_xaxes(hoverformat="%b %Y")
        fig.update_yaxes(ticksuffix="%")
        ui.show(ui.style(fig, height=360))

with right, st.container(border=True):
    st.subheader("Correlation with drivers")
    st.caption("Pearson correlation of the monthly values (−1 to +1)")
    if corr and corr["variables"]:
        labels = [LABELS.get(v, v) for v in corr["variables"]]
        z = corr["matrix"]
        heat = go.Figure(go.Heatmap(
            z=z, x=labels, y=labels, zmin=-1, zmax=1, colorscale=ui.DIVERGING, xgap=2, ygap=2,
            text=[[ui.num(v) for v in row] for row in z], texttemplate="%{text}",
            hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>", colorbar=dict(thickness=10)))
        heat.update_yaxes(autorange="reversed", gridcolor="white")
        ui.show(ui.style(heat, height=260, legend=False))
        for var, r in (corr["with_price"] or {}).items():
            if r is not None:
                st.markdown(f"**Food prices ↔ {LABELS.get(var, var)}:** {r:+.2f} · {strength(r)}")
        st.caption(f"{corr['observations']} months compared")

# ---- seasonality and currency ----
left, right = st.columns(2)
with left, st.container(border=True):
    st.subheader(f"Seasonality · {commodity}")
    st.caption("Average deviation from the yearly mean, by month · red = pricier than usual, blue = cheaper")
    sea = ui.guard(lambda: api.seasonality(commodity, country), "seasonality")
    if sea:
        sd = pd.DataFrame(sea)
        sd["name"] = sd["month"].map(lambda m: calendar.month_abbr[int(m)])
        fig = go.Figure(go.Bar(
            x=sd["name"], y=sd["avg_deviation_pct"],
            marker=dict(color=[ui.RED if v > 0 else ui.DOWN for v in sd["avg_deviation_pct"]], cornerradius=4),
            customdata=sd["observations"],
            hovertemplate="%{x}: %{y:+.1f}% (%{customdata} prices)<extra></extra>"))
        fig.update_yaxes(ticksuffix="%")
        ui.show(ui.style(fig, height=320, legend=False))
    elif sea is not None:
        st.info("Not enough full years of data for this commodity.")

with right, st.container(border=True):
    st.subheader(f"Price in EGP vs in USD · {commodity}")
    cv = ui.guard(lambda: api.currency_view(commodity, country), "the currency view")
    if cv and cv["series"]:
        c = pd.DataFrame(cv["series"])
        c["date"] = pd.to_datetime(c["date"])
        st.caption(f"Both = 100 in {ui.month(cv['base_date'])} · in EGP {ui.pct(cv['local_change_pct'], 0)}, "
                   f"in USD {ui.pct(cv['usd_change_pct'], 0)}")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=c["date"], y=c["local_index"], mode="lines", name="In EGP",
                                 line=dict(color=ui.BLUE, width=2), customdata=c["price"],
                                 hovertemplate="%{y:.0f} (%{customdata:.2f} EGP)<extra>In EGP</extra>"))
        fig.add_trace(go.Scatter(x=c["date"], y=c["usd_index"], mode="lines", name="In USD",
                                 line=dict(color=ui.ORANGE, width=2), customdata=c["usd_price"],
                                 hovertemplate="%{y:.0f} ($%{customdata:.2f})<extra>In USD</extra>"))
        fig.update_layout(hovermode="x unified")
        fig.update_xaxes(hoverformat="%b %Y")
        ui.show(ui.style(fig, height=320, y_title="Index (start = 100)"))
        st.caption("If the EGP line climbs while the USD line stays flat, the rise mostly reflects "
                   "the pound losing value rather than the food getting scarcer.")

# ---- volatility ----
with st.container(border=True):
    st.subheader("Price volatility")
    group = st.segmented_control("Group by", ["commodity", "category"], default="commodity",
                                 format_func=str.title) or "commodity"
    vol = ui.guard(lambda: api.volatility(country, group), "volatility")
    if vol:
        v = pd.DataFrame(vol).head(15).sort_values("volatility")
        st.caption("Standard deviation of month-to-month % change (top 15) · higher = less predictable prices")
        fig = go.Figure(go.Bar(
            x=v["volatility"], y=v[group], orientation="h", marker=dict(color=ui.BLUE, cornerradius=4),
            text=[f"{x:.1f}%" for x in v["volatility"]], textposition="outside", cliponaxis=False,
            customdata=v[["avg_monthly_change", "observations"]].to_numpy(),
            hovertemplate="%{y}: %{x:.1f}%<br>average monthly change %{customdata[0]:+.1f}% "
                          "· %{customdata[1]} months<extra></extra>"))
        fig.update_xaxes(ticksuffix="%")
        ui.show(ui.style(fig, height=max(260, 30 * len(v) + 60), legend=False))
