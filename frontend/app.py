"""FoodPulse: Streamlit frontend.

Run (with the API running on http://localhost:8000):
    streamlit run app.py
"""
import streamlit as st

from core import api

st.set_page_config(page_title="FoodPulse", page_icon="🌾", layout="wide")
st.markdown("<style>.block-container{padding-top:2.2rem}</style>", unsafe_allow_html=True)

pages = st.navigation([
    st.Page("views/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("views/prices.py", title="Price Explorer", icon=":material/show_chart:"),
    st.Page("views/forecast.py", title="Forecast", icon=":material/trending_up:"),
    st.Page("views/anomalies.py", title="Anomalies", icon=":material/warning:"),
    st.Page("views/insights.py", title="Insights", icon=":material/insights:"),
    st.Page("views/system.py", title="Data & Models", icon=":material/storage:"),
])

with st.sidebar:
    st.markdown("### 🌾 FoodPulse")
    st.caption("Food market intelligence for Egypt")
    try:
        h = api.health()
        st.success(f"API connected · {h.get('database', '?')}", icon="🟢")
        models = (h.get("models") or {}).get("models") or {}
        placeholders = [k.replace("_model", "") for k, m in models.items() if m.get("source") != "team"]
        if placeholders:
            note = f"Placeholder models in use: {', '.join(placeholders)}."
            if "price" not in placeholders:
                note += " Price forecasts use the team's model."
            st.info(note, icon="ℹ️")
    except api.ApiError as exc:
        st.error(exc.detail, icon="🔌")
    if st.button("Refresh data", width="stretch"):
        api.clear_cache()
        st.rerun()
    st.caption(f"API: {api.API_URL}")

pages.run()
