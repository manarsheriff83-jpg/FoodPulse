# FoodPulse: Data & Model Contracts

This file is the agreement between the team members. As long as everyone
respects it, each person can work independently and the parts plug together.

> The CSVs in `data/processed/` are the **team's integrated dataset** (WFP prices for
> Egypt + USD/EGP), converted to this format by `backend/scripts/import_team_dataset.py`.
> Synthetic sample data in the same format can be generated into `data/sample/` with
> `backend/scripts/generate_sample_data.py`.

---

## 1. Data Contract (Person 1 → Person 4)

All files are CSV, UTF-8, comma separated, in `data/processed/`.
Dates are **monthly**, ISO format `YYYY-MM-DD`, always the **first day of the month**.

### `food_prices.csv` (required)

| column | type | example | notes |
|---|---|---|---|
| date | date | 2024-03-01 | first day of month |
| country | text | Egypt | English name, consistent across all files |
| admin1 | text | Cairo | region / governorate |
| market | text | Cairo | market name |
| latitude | float | 30.04 | optional (may be empty) |
| longitude | float | 31.24 | optional (may be empty) |
| category | text | cereals and tubers | WFP category |
| commodity | text | Rice | commodity name |
| unit | text | KG | KG, L, Dozen, ... |
| currency | text | EGP | ISO currency code |
| pricetype | text | Retail | Retail / Wholesale |
| price | float | 32.5 | local currency, > 0 |
| usdprice | float | 0.68 | optional |

Unique key: `(date, market, commodity, pricetype)`.

### `economic_indicators.csv` (optional but recommended)

| column | type | example | notes |
|---|---|---|---|
| date | date | 2024-03-01 | |
| country | text | Egypt | same spelling as food_prices |
| iso3 | text | EGY | |
| currency | text | EGP | |
| exchange_rate | float | 47.2 | local currency per 1 USD |
| cpi | float | 312.4 | optional |
| inflation_rate | float | 33.1 | year-over-year % |

Unique key: `(date, country)`.

### `weather.csv` (optional)

| column | type | example | notes |
|---|---|---|---|
| date | date | 2024-03-01 | |
| country | text | Egypt | |
| admin1 | text | Cairo | same spelling as food_prices.admin1 |
| avg_temp | float | 21.3 | °C, monthly mean |
| rainfall_mm | float | 4.2 | monthly total |

Unique key: `(date, country, admin1)`.

---

## 2. Model Contract (Person 3 → Person 4)

Put the files in `ml_models/`:

```
ml_models/
  foodpulse_random_forest.pkl  # price regression (team model, installed)
  trend_model.joblib           # classification (placeholder until delivered)
  anomaly_model.joblib         # anomaly detection (placeholder until delivered)
  model_meta.json              # describes the 3 models (see below)
```

Any file name works (`.joblib` or `.pkl`): `model_meta.json` says which file each model is.

### Rules

1. Each `.joblib` file contains **one scikit-learn compatible object** (ideally a
   `Pipeline` that does its own encoding/scaling) with `.predict(df)`.
2. The model receives a **pandas DataFrame** whose columns are exactly the
   `features` listed for it in `model_meta.json`.
3. Use the same library versions as `backend/requirements.txt`
   (scikit-learn 1.6.1, xgboost 2.1.3, joblib 1.4.2). Different versions are the
   #1 cause of "model won't load".

### Features the backend can compute (per commodity × market × month `t`)

| feature | meaning |
|---|---|
| `commodity`, `market`, `country`, `category` | text (encode inside your Pipeline) |
| `month` | 1–12 |
| `price` | price at month t |
| `price_lag_1`, `price_lag_2`, `price_lag_3` | price at t-1, t-2, t-3 |
| `pct_change_1` | (price_t / price_{t-1}) - 1 |
| `pct_change_3` | (price_t / price_{t-3}) - 1 |
| `rolling_mean_3`, `rolling_std_3` | over t-2..t |
| `rolling_mean_6`, `rolling_std_6` | over t-5..t |
| `zscore_6` | (price - rolling_mean_6) / rolling_std_6 |
| `inflation_rate`, `exchange_rate` | country, month t |
| `avg_temp`, `rainfall_mm` | region, month t |
| `fx_change_1` | exchange_rate(t) - exchange_rate(t-1) |
| `item` | commodity with its unit, e.g. `Rice (KG)` |
| `next_year`, `next_month` | calendar year / month of t+1 (the month being predicted) |

The single source of truth for this is `backend/app/ml/features.py`. If you need
a new feature, add it there so that training and serving compute it identically.

### `model_meta.json`

```json
{
  "version": "0.1.0",
  "price_model": {
    "file": "price_model.joblib",
    "features": ["commodity", "market", "month", "price", "price_lag_1", "..."],
    "target": "log_return",
    "metrics": {"mae": 0.0, "rmse": 0.0, "mape": 0.0}
  },
  "trend_model": {
    "file": "trend_model.joblib",
    "features": ["..."],
    "classes": ["down", "stable", "up"],
    "threshold_pct": 2.0,
    "metrics": {"accuracy": 0.0, "f1_macro": 0.0}
  },
  "anomaly_model": {
    "file": "anomaly_model.joblib",
    "features": ["pct_change_1", "zscore_6"],
    "metrics": {}
  }
}
```

- `price_model.target`: `"log_return"` = `log(price_{t+1} / price_t)`; `"change"` =
  `price_{t+1} - price_t` (the team's Random Forest); `"pct_change"` = % change;
  `"price"` = `price_{t+1}` directly.
- `feature_map` (optional): maps the model's column names to the features above, so a model
  trained with its own names is used as is. Example from the installed Random Forest:
  `{"item": "item", "year": "next_year", "month_num": "next_month", "price_lag_1": "price",
  "fx_lag_1": "exchange_rate", "fx_change_lag_1": "fx_change_1"}`.
- `commodities` (optional): the commodities the model was trained on. Others are refused
  with a clear message and hidden from the forecast page.
- `source`: `"team"` for a delivered model (anything else counts as a placeholder; the
  placeholder training script never overwrites a team model). `name` is shown on the page.
- `trend_model` predicts the direction of month t+1 vs t. `predict_proba` is used if available.
  The platform uses the labels `up` / `stable` / `down`. `Increasing` / `Decreasing` / `Stable`
  are also accepted, and integer classes (e.g. XGBoost with a LabelEncoder) are mapped through
  `classes`, which must then list the names in the encoder's order.
- `anomaly_model` follows the scikit-learn convention: `predict` returns `-1` for
  anomaly, `1` for normal; `score_samples` / `decision_function` used for the score if available.

Until the real models arrive, `backend/scripts/train_placeholder_models.py`
trains simple placeholder models that follow this exact contract.
