"""Data & Models: what is in the database and which models the API has loaded."""
import pandas as pd
import streamlit as st

from core import api, ui

ui.page("Data & models", "Database contents, loaded models and connection status")

h = ui.guard(api.health, "the API status")
if h is None:
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("API", "Connected" if h.get("status") == "ok" else h.get("status", "?"))
c2.metric("Database", h.get("database", "?"))
c3.metric("Price rows", f"{h.get('prices', 0):,}")
saved = ui.guard(lambda: api.stored_forecasts(limit=500), "saved forecasts") or []
c4.metric("Saved forecasts", len(saved))

# ---- models ----
with st.container(border=True):
    st.subheader("Models")
    status = h.get("models") or {}
    st.caption(f"Model set version {status.get('version') or '—'} · loaded from ml_models/model_meta.json")
    rows = []
    for key, info in (status.get("models") or {}).items():
        metrics = (status.get("metrics") or {}).get(key) or {}
        rows.append({
            "Model": key.replace("_model", "").title(),
            "Name": info.get("name") or "—",
            "Source": "✅ Team" if info.get("source") == "team" else "⏳ Placeholder",
            "Covers": ", ".join(info["commodities"]) if info.get("commodities") else "All commodities",
            "Metrics": " · ".join(f"{k.upper()} {v}" for k, v in metrics.items()) or "—",
        })
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for key, err in (status.get("errors") or {}).items():
        st.error(f"{key}: {err}")

# ---- data coverage ----
with st.container(border=True):
    st.subheader("Commodities in the database")
    comms = ui.guard(api.commodities, "commodities") or []
    if comms:
        df = pd.DataFrame(comms)
        for col in ("first_date", "last_date"):
            df[col] = pd.to_datetime(df[col])
        df["Tracked"] = df["is_fresh"].map({True: "✅ Yes", False: "— No"})
        df["Forecast"] = df.get("can_forecast", df["is_fresh"]).map({True: "✅ Yes", False: "— No"})
        st.caption(f"{len(df)} commodities · {int(df['is_fresh'].sum())} still tracked · "
                   f"{int(df.get('can_forecast', df['is_fresh']).sum())} can be forecast")
        st.dataframe(
            df[["name", "category", "unit", "first_date", "last_date", "observations", "Tracked", "Forecast"]],
            hide_index=True, width="stretch", column_config={
                "name": "Commodity", "category": "Category", "unit": "Unit",
                "first_date": st.column_config.DateColumn("First price", format="MMM YYYY"),
                "last_date": st.column_config.DateColumn("Last price", format="MMM YYYY"),
                "observations": st.column_config.ProgressColumn(
                    "Prices", min_value=0, max_value=int(df["observations"].max()), format="%d"),
            })

with st.container(border=True):
    st.subheader("Recently saved forecasts")
    if saved:
        sv = pd.DataFrame(saved)
        sv["last_requested_at"] = pd.to_datetime(sv["last_requested_at"])
        st.dataframe(sv[["id", "commodity", "market", "base_date", "horizon", "expected_change_pct", "model_name",
                         "request_count", "last_requested_at"]].head(20),
                     hide_index=True, width="stretch", column_config={
                         "id": "#", "commodity": "Commodity", "market": "Market", "base_date": "From",
                         "horizon": "Months",
                         "expected_change_pct": st.column_config.NumberColumn("Expected change", format="%+.1f%%"),
                         "model_name": "Model", "request_count": "Requested",
                         "last_requested_at": st.column_config.DatetimeColumn("Last requested (UTC)",
                                                                              format="D MMM YYYY, HH:mm"),
                     })
    else:
        st.info("No forecasts saved yet. Run one on the Forecast page.")
