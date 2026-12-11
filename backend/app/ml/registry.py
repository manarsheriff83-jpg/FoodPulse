"""Loads the 3 models described in ml_models/model_meta.json and serves predictions."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

log = logging.getLogger("foodpulse.ml")

# the frontend uses up / stable / down; other common names are mapped to them
TREND_SYNONYMS = {
    "increasing": "up", "increase": "up", "rising": "up", "rise": "up",
    "decreasing": "down", "decrease": "down", "falling": "down", "fall": "down",
    "flat": "stable", "steady": "stable",
}


@dataclass
class LoadedModel:
    name: str
    model: Any
    features: list[str]
    meta: dict = field(default_factory=dict)

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """The model's input columns. `feature_map` in model_meta.json maps a model's own
        column names to the platform's (e.g. "price_lag_1": "price" when the model's lag-1
        is counted from the month being predicted)."""
        fmap = self.meta.get("feature_map") or {}
        source = [fmap.get(f, f) for f in self.features]
        missing = [s for s in source if s not in df.columns]
        if missing:
            raise ValueError(f"{self.name}: missing features {missing}")
        x = df[source].copy()
        x.columns = self.features
        return x

    @property
    def commodities(self) -> list[str] | None:
        """Commodities the model was trained on (None = no restriction)."""
        return self.meta.get("commodities")


class ModelRegistry:
    def __init__(self) -> None:
        self.models: dict[str, LoadedModel] = {}
        self.meta: dict = {}
        self.errors: dict[str, str] = {}

    def load(self, models_dir: Path) -> None:
        self.models.clear()
        self.errors.clear()
        meta_path = models_dir / "model_meta.json"
        if not meta_path.exists():
            self.errors["meta"] = f"{meta_path} not found"
            log.warning(self.errors["meta"])
            return
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in ("price_model", "trend_model", "anomaly_model"):
            info = self.meta.get(key)
            if not info:
                self.errors[key] = "not described in model_meta.json"
                continue
            try:
                obj = joblib.load(models_dir / info["file"])
                self.models[key] = LoadedModel(key, obj, list(info["features"]), info)
                log.info("Loaded %s (%s)", key, info["file"])
            except Exception as exc:  # keep the API up even if one model is broken
                self.errors[key] = f"{type(exc).__name__}: {exc}"
                log.exception("Failed to load %s", key)

    def get(self, key: str) -> LoadedModel:
        if key not in self.models:
            raise RuntimeError(self.errors.get(key, f"{key} is not loaded"))
        return self.models[key]

    def status(self) -> dict:
        return {
            "version": self.meta.get("version"),
            "loaded": sorted(self.models),
            "models": {k: {"name": m.meta.get("name"), "source": m.meta.get("source", "placeholder"),
                           "commodities": m.commodities} for k, m in self.models.items()},
            "errors": self.errors,
            "metrics": {k: m.meta.get("metrics", {}) for k, m in self.models.items()},
        }

    # ---- predictions ----
    def predict_next_price(self, df: pd.DataFrame) -> np.ndarray:
        m = self.get("price_model")
        raw = np.asarray(m.model.predict(m.frame(df)), dtype=float)
        target = m.meta.get("target", "log_return")
        last = df["price"].to_numpy(dtype=float)
        if target == "log_return":
            return last * np.exp(raw)
        if target == "change":          # next price - last price, in local currency
            return last + raw
        if target == "pct_change":      # % change from the last price
            return last * (1 + raw / 100)
        return raw

    def _trend_label(self, value, names: list[str]) -> str:
        """Map a model's class to up / stable / down.

        Accepts integer-encoded classes (e.g. XGBoost: index into model_meta "classes")
        and other spellings such as Increasing / Decreasing / Stable.
        """
        if isinstance(value, (int, np.integer)) and 0 <= int(value) < len(names):
            value = names[int(value)]
        label = str(value).strip().lower()
        return TREND_SYNONYMS.get(label, label)

    def predict_trend(self, df: pd.DataFrame) -> tuple[list[str], list[dict[str, float]] | None]:
        m = self.get("trend_model")
        x = m.frame(df)
        names = [str(c) for c in m.meta.get("classes", [])]
        labels = [self._trend_label(v, names) for v in m.model.predict(x)]
        probs = None
        if hasattr(m.model, "predict_proba"):
            classes = [self._trend_label(c, names) for c in getattr(m.model, "classes_", names)]
            p = m.model.predict_proba(x)
            probs = [{c: round(float(v), 4) for c, v in zip(classes, row)} for row in p]
        return labels, probs

    def detect_anomalies(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        m = self.get("anomaly_model")
        x = m.frame(df).fillna(0)
        flags = np.asarray(m.model.predict(x)) == -1
        if hasattr(m.model, "score_samples"):
            scores = -np.asarray(m.model.score_samples(x), dtype=float)  # higher = more anomalous
        elif hasattr(m.model, "decision_function"):
            scores = -np.asarray(m.model.decision_function(x), dtype=float)
        else:
            scores = flags.astype(float)
        return flags, scores


registry = ModelRegistry()
