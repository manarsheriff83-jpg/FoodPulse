"""The team's model runs through the platform's feature pipeline exactly as in the notebook."""
import numpy as np
import pandas as pd
import pytest

TEAM_ITEMS = ["Beans (fava, dry)", "Lentils", "Pasta", "Rice", "Sugar", "Tomatoes"]


def test_team_model_matches_notebook(client):
    from app.database import SessionLocal
    from app.ml.features import add_series_features
    from app.ml.registry import registry
    from app.services.data import load_prices

    with SessionLocal() as db:
        df = load_prices(db)
    f = add_series_features(df[df["commodity"].isin(TEAM_ITEMS)])
    test = f[(f["date"] + pd.DateOffset(months=1) >= "2022-06-01") & f["next_price"].notna()]
    test = test.dropna(subset=["exchange_rate", "fx_change_1"])
    pred = registry.predict_next_price(test)
    mae = float(np.abs(test["next_price"].to_numpy() - pred).mean())
    assert len(test) == 114                      # same test rows as the notebook
    assert mae == pytest.approx(1.2956, abs=0.05)  # notebook: MAE 1.2956


@pytest.mark.parametrize("value,expected", [
    ("Increasing", "up"), ("Decreasing", "down"), ("Stable", "stable"), ("up", "up"), (2, "up"), (0, "down"),
])
def test_trend_label_names(value, expected):
    from app.ml.registry import ModelRegistry
    assert ModelRegistry()._trend_label(value, ["down", "stable", "up"]) == expected
