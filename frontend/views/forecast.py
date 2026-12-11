"""Forecast: run the price model live, back-test it on a past month, and review stored forecasts."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import api, ui

ui.page("Price forecast", "Machine-learning forecast computed in real time and saved to the database")

mkts = [m["name"] for m in ui.guard(lambda: api.markets(), "markets") or []]
if not mkts:
    st.stop()

f1, f2, f3, f4 = st.columns([1.2, 1.2, 0.8, 1.4])
with f1:
    market = st.selectbox("Market", mkts, index=ui.remember("market", mkts))
    ui.store("market", market)
comms = ui.guard(lambda: api.commodities(market=market), "commodities") or []
forecastable = [c["name"] for c in comms if c.get("can_forecast", c.get("is_fresh", True))]
if not forecastable:
    st.info("No commodity in this market can be forecast (no recent prices, or not covered by the price model).")
    st.stop()
with f2:
    commodity = st.selectbox("Commodity", forecastable, index=ui.remember("commodity", forecastable, "Lentils"))
    ui.store("commodity", commodity)
with f3:
    horizon = st.selectbox("Months ahead", [1, 3, 6, 9, 12], index=2)
with f4:
    mode = st.radio("Start from", ["Latest data", "A past month (back-test)"], horizontal=True,
                    help="A back-test forecasts from a past month using only the prices known then, "
                         "so it can be compared with what really happened.")

hist_all = ui.guard(lambda: api.price_series(commodity, market), "the price history")
if not hist_all:
    st.stop()
series = pd.DataFrame(hist_all["series"])
series["date"] = pd.to_datetime(series["date"])
as_of = None
if mode.startswith("A past"):
    months = series["date"].iloc[4:-1]  # need some history before, and data after
    if months.empty:
        st.info("Not enough history for a back-test.")
        st.stop()
    labels = {ui.month(d): d for d in months}
    keys = list(labels)
    default = max(0, len(keys) - 13)  # about a year before the end
    pick = st.select_slider("Forecast from", options=keys, value=keys[default])
    as_of = labels[pick].strftime("%Y-%m-%d")

others = [c["name"] for c in comms if c["name"] not in forecastable]
st.caption("Forecasts use the team's model for the commodities it was trained on. "
           + (f"Not available here: {len(others)} other commodities." if others else ""))

if st.button("Run forecast", type="primary"):
    with st.spinner("Computing the forecast…"):
        result = ui.guard(lambda: api.forecast(commodity, market, horizon, as_of=as_of), "the forecast")
    if result:
        st.session_state["forecast_result"] = result

res = st.session_state.get("forecast_result")
if res and (res["commodity"], res["market"]) != (commodity, market):
    res = None

if res:
    pts = pd.DataFrame(res["forecast"])
    pts["date"] = pd.to_datetime(pts["date"])
    hist = pd.DataFrame(res["history"])
    hist["date"] = pd.to_datetime(hist["date"])
    unit = f"{res['currency']} / {res['unit']}"
    end = pts.iloc[-1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Last known price", ui.num(res["last_price"]), help=f"{unit} · {ui.month(res['last_date'])}")
    m2.metric(f"Predicted, {ui.month(end['date'])}", ui.num(end["price"]),
              help=f"Range {ui.num(end['lower'])} – {ui.num(end['upper'])}")
    m3.metric("Expected change", f"{ui.arrow(res['expected_change_pct'])} {ui.pct(res['expected_change_pct'])}",
              help=f"Over {len(pts)} months")
    trend = res.get("trend") or {}
    m4.metric("Next month", ui.trend_label(trend.get("label")),
              help=(f"From the price forecast: {ui.pct(trend['change_pct'])} next month"
                    if trend.get("change_pct") is not None else "From the trend model"))

    actual = pd.DataFrame()
    if res.get("as_of"):
        actual = series[series["date"] > pd.Timestamp(res["last_date"])].head(len(pts) + 2)

    with st.container(border=True):
        st.subheader(f"{commodity} · {market}")
        st.caption(f"{unit} · model: {res.get('model_name') or res.get('model_version')}"
                   + (f" · back-test from {ui.month(res['as_of'])}" if res.get("as_of") else ""))
        link = pd.concat([hist.tail(1)[["date", "price"]], pts[["date", "price"]]])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(pts["date"]) + list(pts["date"][::-1]),
                                 y=list(pts["upper"]) + list(pts["lower"][::-1]),
                                 fill="toself", fillcolor=ui.BAND, line=dict(width=0), mode="lines",
                                 name="Uncertainty range", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=hist["date"], y=hist["price"], mode="lines", name="History",
                                 line=dict(color=ui.BLUE, width=2),
                                 hovertemplate="%{y:,.2f}<extra>History</extra>"))
        fig.add_trace(go.Scatter(x=link["date"], y=link["price"], mode="lines+markers", name="Forecast",
                                 line=dict(color=ui.ORANGE, width=2, dash="dash"),
                                 marker=dict(size=8, line=dict(color="white", width=2)),
                                 hovertemplate="%{y:,.2f}<extra>Forecast</extra>"))
        if not actual.empty:
            fig.add_trace(go.Scatter(x=actual["date"], y=actual["price"], mode="lines+markers",
                                     name="What really happened", line=dict(color=ui.BLUE, width=2, dash="dot"),
                                     marker=dict(size=8, symbol="diamond", line=dict(color="white", width=2)),
                                     hovertemplate="%{y:,.2f}<extra>Actual</extra>"))
        fig.update_layout(hovermode="x unified")
        fig.update_xaxes(hoverformat="%b %Y")
        ui.show(ui.style(fig, height=420, y_title=unit))

    table = pts.rename(columns={"date": "Month", "price": "Predicted", "lower": "From", "upper": "To"})
    table["Change vs last price"] = (table["Predicted"] / res["last_price"] - 1) * 100
    if not actual.empty:
        table = table.merge(actual[["date", "price"]].rename(columns={"date": "Month", "price": "Actual"}),
                            on="Month", how="left")
        table["Error"] = table["Predicted"] - table["Actual"]
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Month": st.column_config.DateColumn(format="MMM YYYY"),
        "Change vs last price": st.column_config.NumberColumn(format="%+.1f%%"),
        **{c: st.column_config.NumberColumn(format="%.2f") for c in ("Predicted", "From", "To", "Actual", "Error")},
    })
    if res.get("forecast_id"):
        st.caption(f"Saved to the database as forecast #{res['forecast_id']}.")
else:
    st.info("Choose a commodity and press **Run forecast**.", icon="👆")

# ---- stored forecasts ----
st.divider()
st.subheader("Saved forecasts")
st.caption(f"Every forecast is stored in the database. Shown: {commodity} · {market}")
saved = ui.guard(lambda: api.stored_forecasts(commodity, market), "saved forecasts") or []
acc = ui.guard(lambda: api.forecast_accuracy(commodity, market), "forecast accuracy")

if not saved:
    st.info("No saved forecasts for this commodity yet.")
else:
    runs = pd.DataFrame(saved)
    runs["Trend"] = runs["trend"].map(ui.trend_label)
    runs["base_date"] = pd.to_datetime(runs["base_date"])
    runs["last_requested_at"] = pd.to_datetime(runs["last_requested_at"])
    st.dataframe(
        runs[["id", "base_date", "horizon", "expected_change_pct", "Trend", "model_name", "request_count",
              "last_requested_at"]],
        hide_index=True, width="stretch", column_config={
            "id": "#", "base_date": st.column_config.DateColumn("From", format="MMM YYYY"),
            "horizon": "Months", "expected_change_pct": st.column_config.NumberColumn("Expected change",
                                                                                      format="%+.1f%%"),
            "model_name": "Model", "request_count": "Requested",
            "last_requested_at": st.column_config.DatetimeColumn("Last requested (UTC)", format="D MMM YYYY, HH:mm"),
        })
    with st.expander("Delete a saved forecast"):
        target = st.selectbox("Forecast", runs["id"].tolist(),
                              format_func=lambda i: f"#{i} · from {ui.month(runs.set_index('id').at[i, 'base_date'])}")
        if st.button("Delete"):
            if ui.guard(lambda: api.delete_forecast(int(target)) or True, "the deletion"):
                st.session_state.pop("forecast_result", None)
                st.rerun()

if acc and acc["checked"]:
    with st.container(border=True):
        st.subheader("Forecast vs actual")
        st.caption("Saved forecast months whose real price is now known (run a back-test to create some)")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Months checked", acc["checked"])
        a2.metric("Average error", ui.num(acc["mae"]), help="Mean absolute error, in local currency")
        a3.metric("Average % error", f"{ui.num(acc['mape'], 1)}%")
        a4.metric("Inside the range", f"{ui.num(acc['within_range_pct'], 0)}%",
                  help="How often the real price fell inside the forecast's uncertainty range")
        steps = pd.DataFrame(acc["by_step"])
        fig = go.Figure(go.Bar(x=steps["step"], y=steps["mape"], marker=dict(color=ui.BLUE, cornerradius=4),
                               customdata=steps["checked"],
                               hovertemplate="%{x} month(s) ahead: %{y:.1f}% error "
                                             "(%{customdata} checked)<extra></extra>"))
        fig.update_xaxes(title="Months ahead", dtick=1)
        fig.update_yaxes(ticksuffix="%")
        ui.show(ui.style(fig, height=260, y_title="Average % error", legend=False))
