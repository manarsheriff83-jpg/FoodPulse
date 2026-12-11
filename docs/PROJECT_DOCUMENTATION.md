# 🌾 FoodPulse — Project Documentation

**AI-Powered Food Price Prediction & Market Intelligence Platform**  
**Team:** Manar Waleed · Arwa Waleed · Mai Waleed · Abdelrahman Eissa

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Repository Structure](#3-repository-structure)
4. [Installation & Running Locally](#4-installation--running-locally)
5. [Data Engineering Pipeline](#5-data-engineering-pipeline)
6. [Database Schema](#6-database-schema)
7. [Machine Learning & Forecasting](#7-machine-learning--forecasting)
8. [Backend REST API Reference](#8-backend-rest-api-reference)
9. [Frontend (Streamlit) Guide](#9-frontend-streamlit-guide)
10. [Automated Testing](#10-automated-testing)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Project Overview

**FoodPulse** turns historical food price observations and macroeconomic indicators into an end-to-end market intelligence platform for **Egypt**:

- **Historical Coverage:** August 2010 → April 2025 (monthly)
- **Dataset Size:** `2,424` price observations across `30` commodities (`7` categories), `189` monthly USD/EGP exchange-rate records, `1` country (`Egypt`), `1` unified market (`National Average`)
- **Still-Tracked Commodities:** `14` commodities with prices in the last 6 months (`FRESH_MONTHS = 6`); the remaining `16` stopped in 2022 or earlier
- **Core Capabilities:**
  - Interactive price exploration in **EGP** and **USD**
  - Market analytics (food basket 1-month & 12-month changes, top movers, volatility, USD/EGP correlation, seasonality)
  - Live **1–12 month price forecasting** with uncertainty bands and automatic persistence in the database
  - **Back-testing (`as_of`)** from past months to compare predictions against actual prices
  - Next-month **trend signals** (`up` / `stable` / `down`) and **anomaly detection**

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph Inputs
        CSV["data/processed/*.csv"]
        MOD["ml_models/ (*.pkl, *.joblib, model_meta.json)"]
    end

    CSV -->|scripts/seed_db.py| DB[(PostgreSQL 16 / SQLite)]

    subgraph Backend["FastAPI Backend (Port 8000)"]
        R["5 Routers (23 Endpoints)"] --> S["Services (data, analytics, forecasting, forecast_store)"]
        S --> F["ml/features.py (Calendar-Aware Features)"]
        F --> REG["ml/registry.py (ModelRegistry)"]
    end

    DB <--> S
    MOD -->|Loaded at startup / reload| REG

    subgraph Frontend["Streamlit App (Port 8501)"]
        V["6 Pages (views/*.py)"] --> C["core/api.py (HTTP Client + 5m Cache)"]
        V --> UI["core/ui.py (Plotly Style & Helpers)"]
    end

    C -->|HTTP JSON| R
```

**Design Principle:** The Streamlit frontend never accesses the database or model files directly. Every metric and prediction flows through the FastAPI backend as the single source of truth.

---

## 3. Repository Structure

```text
frontend-dashboard-main/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app, lifespan (DB init + model load), CORS
│   │   ├── config.py                # Pydantic Settings (DATABASE_URL, DATA_DIR, MODELS_DIR)
│   │   ├── database.py              # SQLAlchemy 2.0 engine, SessionLocal, get_db()
│   │   ├── models.py                # 9 ORM models
│   │   ├── ml/
│   │   │   ├── features.py          # Calendar-aware lags, rolling stats, extra features
│   │   │   └── registry.py          # ModelRegistry: loads models, maps labels, runs inference
│   │   ├── routers/                 # HTTP endpoints (meta, prices, analytics, predictions, forecasts)
│   │   └── services/                # Business logic (data, analytics, forecasting, forecast_store)
│   ├── scripts/
│   │   ├── build_integrated_dataset.py
│   │   ├── import_team_dataset.py
│   │   ├── seed_db.py
│   │   ├── generate_sample_data.py
│   │   └── train_placeholder_models.py
│   ├── tests/                       # 32 pytest tests (test_api.py, test_models.py)
│   ├── requirements.txt
│   └── requirements-dev.txt
├── frontend/
│   ├── app.py                       # Navigation & sidebar (API status + cache refresh)
│   ├── core/
│   │   ├── api.py                   # API client with st.cache_data(ttl=300) & ApiError
│   │   └── ui.py                    # Palette, formatting, guard(), Plotly style
│   ├── views/                       # dashboard.py, prices.py, forecast.py, anomalies.py, insights.py, system.py
│   ├── tests/                       # 27 pytest AppTest tests (test_ui.py, test_live.py)
│   ├── requirements.txt
│   └── requirements-dev.txt
├── data/
│   └── processed/                   # food_prices.csv, economic_indicators.csv
├── ml_models/                       # foodpulse_random_forest.pkl, trend_model.joblib, anomaly_model.joblib, model_meta.json
├── docs/
│   ├── DATA_CONTRACT.md
│   ├── PROJECT_DOCUMENTATION.md
│   ├── FoodPulse_Presentation.html
│   └── screenshots/
└── docker-compose.yml
```

---

## 4. Installation & Running Locally

### Prerequisites
- **Python 3.12** (two separate virtual environments are required: `backend/.venv` uses `pandas==2.2.3` and `scikit-learn==1.6.1` to match the trained models, while `frontend/.venv` uses `pandas==3.1.2` and `streamlit==1.68.0`).
- *(Optional)* **Docker Desktop** for PostgreSQL + containerized deployment.

### Option A: Local Setup (SQLite, Zero DB Setup)

**1. Setup & Run Backend (`http://localhost:8000`)**
```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python scripts/seed_db.py
uvicorn app.main:app --reload
```

**2. Setup & Run Frontend (`http://localhost:8501`)**
```powershell
cd frontend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

### Option B: Docker Compose (PostgreSQL 16 + API + Streamlit)
```bash
docker compose up -d --build
docker compose exec api python scripts/seed_db.py
```

### Configuration (`backend/app/config.py`)
| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite:///<repo>/data/foodpulse.db` | SQLAlchemy connection string (PostgreSQL or SQLite) |
| `DATA_DIR` | `<repo>/data/processed` | Directory containing processed CSVs |
| `MODELS_DIR` | `<repo>/ml_models` | Directory containing `model_meta.json` and model files |
| `CORS_ORIGINS` | `["*"]` | Allowed CORS origins |
| `FOODPULSE_API_URL` | `http://localhost:8000` | Used by `frontend/core/api.py` to reach the backend |

---

## 5. Data Engineering Pipeline

1. **`backend/scripts/build_integrated_dataset.py`**  
   Reads WFP Egypt food prices (`wfp_food_prices_egy.csv`, dropping the HXL tag row) and merges daily + monthly USD/EGP exchange rates using backward `merge_asof` on `date`. Writes `integrated_dataset.csv` and `exchange_rates_monthly.csv` to `data/raw/`.
2. **`backend/scripts/import_team_dataset.py`**  
   Converts the integrated dataset to the platform contract ([DATA_CONTRACT.md](file:///C:/Users/1.000/Downloads/frontend-dashboard-main/frontend-dashboard-main/docs/DATA_CONTRACT.md)):
   - Merges `National Average` and `Cairo (national average)` into a single market (`National Average`), preferring the newer series on overlapping months
   - Drops commodities with fewer than `6` observations (`MIN_OBS = 6`)
   - Normalizes all dates to the first day of the month
   - Outputs `data/processed/food_prices.csv` and `data/processed/economic_indicators.csv`
3. **`backend/scripts/seed_db.py`**  
   Drops and recreates all tables, inserts dimension tables (`countries`, `categories`, `commodities`, `markets`), and bulk-inserts fact rows (`prices`, `economic_indicators`, and optional `weather`).

---

## 6. Database Schema

Defined in `backend/app/models.py` using SQLAlchemy 2.0 (compatible with PostgreSQL 16 and SQLite):

| Table | Role | Key Columns & Constraints |
|---|---|---|
| `countries` | Dimension | `name` (unique), `iso3`, `currency` |
| `markets` | Dimension | `name`, `admin1`, `latitude`, `longitude`, `country_id` (unique `(name, country_id)`) |
| `categories` | Dimension | `name` (unique) |
| `commodities` | Dimension | `name` (unique), `unit`, `category_id` (`ON DELETE SET NULL`) |
| `prices` | Fact | `commodity_id`, `market_id`, `date`, `price`, `usd_price`, `currency`, `price_type` (unique `(commodity_id, market_id, date, price_type)`, index `ix_price_lookup`) |
| `economic_indicators` | Fact | `country_id`, `date`, `inflation_rate`, `exchange_rate`, `cpi` (unique `(country_id, date)`) |
| `weather` | Fact | `country_id`, `admin1`, `date`, `avg_temp`, `rainfall_mm` (unique `(country_id, admin1, date)`) |
| `forecast_runs` | Fact | `commodity_id`, `market_id`, `base_date`, `base_price`, `horizon`, `model_name`, `model_version`, `trend`, `expected_change_pct`, `request_count`, `last_requested_at` |
| `forecast_points` | Fact | `run_id`, `step`, `target_date`, `price`, `lower`, `upper` (unique `(run_id, step)`) |

---

## 7. Machine Learning & Forecasting

### Installed Models (`ml_models/model_meta.json`, Version `1.0.0`)

| Key | File | Source | Details |
|---|---|---|---|
| `price_model` | `foodpulse_random_forest.pkl` | **Team** | Random Forest predicting next-month price change (`target: "change"`) for `6` commodities: `Beans (fava, dry)`, `Lentils`, `Pasta`, `Rice`, `Sugar`, `Tomatoes`. Test metrics (2022-06 → 2025-04, 114 rows): **MAE `1.2956` EGP**, **RMSE `2.1329`**, **MAPE `6.72%`** (baseline MAE `1.3178`). |
| `trend_model` | `trend_model.joblib` | Placeholder | `HistGradientBoostingClassifier` (`down` / `stable` / `up`, `±2.0%`). For the 6 team-covered commodities, `/api/predict/price` and `/api/trends` derive the trend from the team's price forecast so direction and forecast never contradict. |
| `anomaly_model` | `anomaly_model.joblib` | Placeholder | `IsolationForest` on `pct_change_1` and `zscore_6`. |

### Feature Engineering (`backend/app/ml/features.py`)
- **Calendar-Aware Lags:** Each `(commodity, market)` series is re-indexed to a full monthly `MS` grid so missing months remain `NaN` and `price_lag_1..3` / `rolling_mean_3,6` / `rolling_std_3,6` never jump over gaps.
- **Additional Features:** `pct_change_1`, `pct_change_3`, `zscore_6`, `fx_change_1`, `item` (`"Commodity (unit)"`), `next_year`, `next_month`.
- **`feature_map`:** Maps the team model's training column names (`item`, `year`, `month_num`, `price_lag_1`, `fx_lag_1`, `fx_change_lag_1`) to the platform features without modifying the `.pkl` file.

### Recursive Forecasting (`backend/app/services/forecasting.py`)
1. Predicts month `t + 1` using the latest features, then appends the prediction to compute `t + 2` up to `horizon` (`1–12` months).
2. Carries forward the latest `exchange_rate` and `inflation_rate` (and same-month weather if present).
3. **MAD Guardrail:** Clips each predicted monthly log-return to `median ± 2.5 × MAD` of the last 36 consecutive monthly returns.
4. **Uncertainty Band:** `price ± (price × MAPE / 100 × √step)`.

---

## 8. Backend REST API Reference

Interactive Swagger documentation is available at **`/docs`** and ReDoc at **`/redoc`**.

### Metadata (`app/routers/meta.py`)
| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | API status, DB dialect, price row count, loaded models |
| `GET` | `/api/countries` | List countries |
| `GET` | `/api/markets` | List markets (optional `country`) |
| `GET` | `/api/commodities` | Commodities with date range, observations, `is_fresh`, `can_forecast` |
| `GET` | `/api/models/status` | Loaded models, source, commodities coverage, metrics, load errors |
| `POST` | `/api/models/reload` | Reload models from `ml_models/` without restarting |

### Prices (`app/routers/prices.py`)
| Method | Path | Description |
|---|---|---|
| `GET` | `/api/prices` | Monthly price series (`commodity` required; optional `market`, `country`, `start`, `end`) + summary stats |
| `GET` | `/api/prices/latest` | Latest price per commodity with consecutive-month `change_pct` and `is_fresh` |

### Analytics (`app/routers/analytics.py`)
| Method | Path | Description |
|---|---|---|
| `GET` | `/api/analytics/summary` | Dashboard KPIs (basket 1m & 12m change, USD/EGP rate & YoY change, counts) |
| `GET` | `/api/analytics/top-movers` | Biggest risers & fallers among tracked commodities (`months`, `limit`) |
| `GET` | `/api/analytics/volatility` | Std. dev. of consecutive monthly % changes (`group_by=commodity\|category\|market`) |
| `GET` | `/api/analytics/correlation` | Pearson correlation matrix & monthly series (`country` required, `window`, `commodity`) |
| `GET` | `/api/analytics/seasonality` | Average % deviation from yearly mean per calendar month (`commodity` required) |
| `GET` | `/api/analytics/currency-view` | Local currency vs USD indexed to `100` (`commodity` required) |
| `GET` | `/api/analytics/compare-markets` | Latest prices and series across markets (`commodity` required) |

### Predictions & Stored Forecasts (`app/routers/predictions.py`, `app/routers/forecasts.py`)
| Method | Path | Description |
|---|---|---|
| `POST` | `/api/predict/price` | Run live forecast (`commodity`, `market`, `horizon` 1–12, optional `as_of`, `save=true`) |
| `POST` | `/api/predict/trend` | Next-month direction (`up` / `stable` / `down`) + probabilities |
| `GET` | `/api/trends` | Latest-month predicted trend for all tracked commodity × market series |
| `GET` | `/api/anomalies` | Flagged price shocks sorted by score (`include_series=true` returns full timeline) |
| `GET` | `/api/forecasts` | List stored forecast runs (`commodity`, `market`, `limit`) |
| `GET` | `/api/forecasts/accuracy` | Compare stored forecast points with actual prices (MAE, MAPE, % within range, by step) |
| `GET` | `/api/forecasts/{forecast_id}` | Get one stored forecast run and its monthly points |
| `DELETE` | `/api/forecasts/{forecast_id}` | Delete a stored forecast (`204`) |

---

## 9. Frontend (Streamlit) Guide

Entry point: `frontend/app.py` (communicates exclusively via `frontend/core/api.py`, with 5-minute `st.cache_data` on `GET` requests).

| Page | File | Purpose |
|---|---|---|
| **Dashboard** | `views/dashboard.py` | 4 KPI tiles, 12-month top movers bar chart, next-month trend signals, latest prices table |
| **Price Explorer** | `views/prices.py` | Country/commodity/market/currency (`EGP` vs `USD`) filters, period slider, monthly change bars, CSV export |
| **Forecast** | `views/forecast.py` | Live 1–12 month forecast, `as_of` back-testing vs actuals, saved forecasts table with delete, accuracy charts |
| **Anomalies** | `views/anomalies.py` | Filterable anomalies table; selecting a row highlights all flagged points on that series' chart |
| **Insights** | `views/insights.py` | Food prices vs USD/EGP, correlation heatmap, seasonality bars, EGP vs USD 100-index, volatility ranking |
| **Data & Models** | `views/system.py` | API/DB health, loaded models & metrics, commodity tracking/forecast coverage, recently saved forecasts |

---

## 10. Automated Testing

All **59 automated tests** run via `pytest`:

```powershell
# Backend (32 tests: API endpoints, DB persistence, back-test accuracy, notebook parity)
cd backend
.venv\Scripts\pytest.exe -v

# Frontend (27 tests: offline API-down handling + live API integration across all 6 pages)
# Start the backend first on port 8000, then:
cd frontend
.venv\Scripts\pytest.exe -v
```

---

## 11. Troubleshooting

| Issue | Cause & Fix |
|---|---|
| `404 Not enough history...` in `/api/predict/price` | Ensure `"market": "National Average"` (the unified market name in the Egypt dataset, not `"Cairo"`). |
| `422` on `/api/predict/price` | The commodity is either no longer tracked (`is_fresh = false`) or not among the `6` commodities covered by `foodpulse_random_forest.pkl`. |
| `Cannot reach the API at http://localhost:8000` | Start the backend (`uvicorn app.main:app --reload`) and click **Refresh data** in the Streamlit sidebar. |
| Model load errors / `503` | Ensure you are using `backend/.venv` (Python 3.12 with `scikit-learn==1.6.1`, `xgboost==2.1.3`, `joblib==1.4.2`). |
| `No data` / empty charts | Run `python scripts/seed_db.py` from `backend/` to create and populate `data/foodpulse.db`. |
