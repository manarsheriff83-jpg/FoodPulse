"""Shared look and helpers for every page: colors, number formats, chart defaults, errors."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import api

# ---- colors (validated reference palette) ----
BLUE = "#257de0"      # actual prices / first series / magnitude
ORANGE = "#f47230"    # forecast / second series
RED = "#dc3c3d"       # price going up (bad for buyers) / anomaly
DOWN = "#257de0"      # price going down: the diverging pair's cool pole
GRAY = "#8a8a8a"      # stable / neutral
BAND = "rgba(244,114,48,0.15)"
GRID = "#ececec"
TEXT = "#191919"
TEXT_2 = "#666666"
DIVERGING = [[0.0, "#1b64be"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f2a1a1"], [1.0, "#c42f30"]]

TREND = {"up": ("▲ Up", RED), "down": ("▼ Down", DOWN), "stable": ("● Stable", GRAY)}


# ---- formatting ----
def num(v: Any, digits: int = 2) -> str:
    if v is None or pd.isna(v):
        return "—"
    return f"{v:,.{digits}f}"


def pct(v: Any, digits: int = 1) -> str:
    if v is None or pd.isna(v):
        return "—"
    if round(v, digits) == 0:   # no "+0.0%" / "-0.0%"
        return f"{0:.{digits}f}%"
    return f"{v:+.{digits}f}%"


def month(d: Any) -> str:
    if d is None or (not isinstance(d, str) and pd.isna(d)):
        return "—"
    return pd.Timestamp(d).strftime("%b %Y")


def arrow(v: Any) -> str:
    if v is None or pd.isna(v) or round(v, 1) == 0:
        return "●"
    return "▲" if v > 0 else "▼"


def trend_label(label: str | None) -> str:
    return TREND.get(label or "", (label or "—", GRAY))[0]


# ---- page scaffolding ----
def page(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def guard(fn: Callable[[], Any], what: str = "this section") -> Any:
    """Run an API call; show a clear message instead of a crash if it fails."""
    try:
        return fn()
    except api.ApiError as exc:
        if exc.status == 0:
            st.error(exc.detail, icon="🔌")
        else:
            st.warning(f"Could not load {what}: {exc.detail}", icon="⚠️")
        return None


def country_select(key: str = "country", allow_all: bool = True) -> str | None:
    """Country filter, shared between pages through session state."""
    names = [c["name"] for c in guard(api.countries, "countries") or []]
    if not names:
        st.stop()
    options = (["All countries"] if allow_all else []) + names
    default = st.session_state.get("country_choice")
    index = options.index(default) if default in options else (1 if allow_all and len(names) == 1 else 0)
    choice = st.selectbox("Country", options, index=index, key=key)
    st.session_state["country_choice"] = choice
    return None if choice == "All countries" else choice


def remember(name: str, options: list[str], fallback: str | None = None) -> int:
    """Index of the last chosen value for a select box (shared between pages)."""
    value = st.session_state.get(f"pick_{name}", fallback)
    return options.index(value) if value in options else 0


def store(name: str, value: Any) -> None:
    st.session_state[f"pick_{name}"] = value


# ---- charts ----
def style(fig: go.Figure, height: int = 380, y_title: str | None = None, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=36 if legend else 12, b=8),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=TEXT),
        hoverlabel=dict(bgcolor="white", font_size=13, bordercolor=GRID),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, ticks="outside", tickcolor=GRID, title=None, automargin=True)
    fig.update_yaxes(gridcolor=GRID, automargin=True, ticklabelstandoff=6, zeroline=True, zerolinecolor="#cfcfcf", title=y_title,
                     title_font=dict(size=12, color=TEXT_2))
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def clean_pct(s: pd.Series) -> pd.Series:
    """Numeric % column for tables: rounded, no "-0.0", missing stays empty."""
    return pd.to_numeric(s, errors="coerce").round(1) + 0.0


def delta_bars(df: pd.DataFrame, label_col: str, value_col: str, hover: str | None = None,
               height: int | None = None) -> go.Figure:
    """Horizontal bars for +/- changes: red = up, blue = down, value labels at the bar end."""
    df = df.sort_values(value_col)
    colors = [RED if v > 0 else DOWN for v in df[value_col]]
    fig = go.Figure(go.Bar(
        x=df[value_col], y=df[label_col], orientation="h", marker=dict(color=colors, cornerradius=4),
        text=[f"{arrow(v)} {pct(v)}" for v in df[value_col]], textposition="outside", cliponaxis=False,
        hovertemplate=hover or f"%{{y}}: %{{x:+.1f}}%<extra></extra>",
    ))
    # leave room for the value labels on both sides so they never hit the category names
    lo, hi = min(df[value_col].min(), 0), max(df[value_col].max(), 0)
    pad = (hi - lo) * 0.32 or 1
    fig.update_xaxes(ticksuffix="%", zeroline=True, range=[lo - (pad if lo < 0 else 0), hi + (pad if hi > 0 else 0)])
    fig = style(fig, height=height or max(240, 34 * len(df) + 60), legend=False)
    fig.update_layout(margin=dict(r=48))
    return fig
