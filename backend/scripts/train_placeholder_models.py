"""Train simple PLACEHOLDER models that follow docs/DATA_CONTRACT.md.

They let the backend and frontend work end-to-end before Person 3 delivers
the real models. Person 3 replaces the files in ml_models/ (same names,
same model_meta.json format) and the API picks them up on restart, or via
POST /api/models/reload.

Usage (after seed_db.py):
    python scripts/train_placeholder_models.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.ml.features import ALL_FEATURES, CATEGORICAL, NUMERIC, add_series_features, add_targets  # noqa: E402
from app.services.data import load_prices  # noqa: E402

SPLIT_DATE = "2023-01-01"  # train on 2010-2022, test on 2023-2025
THRESHOLD = 2.0


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])


def main() -> None:
    out = settings.models_dir
    meta_path = out / "model_meta.json"
    old_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    team_price = old_meta.get("price_model", {}).get("source") == "team"

    with SessionLocal() as db:
        df = load_prices(db)
    df = add_targets(add_series_features(df), THRESHOLD)
    df = df.dropna(subset=["price_lag_1", "target_log_return"])
    train, test = df[df["date"] < SPLIT_DATE], df[df["date"] >= SPLIT_DATE]
    print(f"train={len(train):,} test={len(test):,}")

    # 1) price regression on next-month log return (skipped when the team's model is installed)
    price = None
    if team_price:
        print("price model: keeping the team's model from model_meta.json")
    else:
        price = Pipeline([("prep", preprocessor()),
                          ("model", HistGradientBoostingRegressor(max_iter=300, random_state=0))])
        # clip rare shocks in the target so the model learns the usual dynamics, not one-off jumps
        # (per country, because inflation levels differ a lot between countries)
        by_country = train.groupby("country")["target_log_return"]
        y = train["target_log_return"].clip(by_country.transform("quantile", 0.03),
                                            by_country.transform("quantile", 0.97))
        price.fit(train[ALL_FEATURES], y)
        pred_price = test["price"] * np.exp(price.predict(test[ALL_FEATURES]))
        actual = test["price"] * np.exp(test["target_log_return"])
        price_metrics = {
            "mae": round(float(mean_absolute_error(actual, pred_price)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(actual, pred_price))), 4),
            "mape": round(float(np.mean(np.abs((actual - pred_price) / actual)) * 100), 2),
        }

    # 2) trend classification
    trend = Pipeline([("prep", preprocessor()),
                      ("model", HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=0))])
    trend.fit(train[ALL_FEATURES], train["target_trend"])
    pred_trend = trend.predict(test[ALL_FEATURES])
    trend_metrics = {
        "accuracy": round(float(accuracy_score(test["target_trend"], pred_trend)), 4),
        "f1_macro": round(float(f1_score(test["target_trend"], pred_trend, average="macro")), 4),
    }

    # 3) anomaly detection on sudden changes
    anomaly_features = ["pct_change_1", "zscore_6"]
    anomaly = IsolationForest(n_estimators=200, contamination=0.01, random_state=0)
    anomaly.fit(df[anomaly_features].fillna(0))

    out.mkdir(parents=True, exist_ok=True)
    if price is not None:
        joblib.dump(price, out / "price_model.joblib")
        price_meta = {"file": "price_model.joblib", "features": ALL_FEATURES,
                      "target": "log_return", "metrics": price_metrics}
    else:
        price_meta = old_meta["price_model"]
    joblib.dump(trend, out / "trend_model.joblib")
    joblib.dump(anomaly, out / "anomaly_model.joblib")
    meta = {
        "version": old_meta.get("version", "0.1.0-placeholder") if team_price else "0.1.0-placeholder",
        "note": ("Price: the team's model. Trend and anomaly: placeholders until the team's models are ready."
                 if team_price else "Placeholder models. Replace with Person 3's trained models."),
        "price_model": price_meta,
        "trend_model": {"file": "trend_model.joblib", "features": ALL_FEATURES,
                        "classes": ["down", "stable", "up"], "threshold_pct": THRESHOLD,
                        "metrics": trend_metrics},
        "anomaly_model": {"file": "anomaly_model.joblib", "features": anomaly_features, "metrics": {}},
    }
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("price:", price_meta.get("metrics"))
    print("trend:", trend_metrics)
    print(f"Saved models to {out}")


if __name__ == "__main__":
    main()
