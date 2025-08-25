# Eskom Demand Forecasting (LightGBM) — VSCode Project

End-to-end, VSCode-friendly project for **forecasting electricity demand (MWh)** by town/province using
**LightGBM regression** with time-series, weather, population, and load-shedding features.

## Quickstart
```bash
# 1) Create & activate venv (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Generate sample data + features
python src/data_prep.py

# 4) Train LightGBM
python src/train_lgbm.py

# 5) Evaluate & explain
python src/evaluate.py

# 6) Launch executive dashboard
streamlit run dashboards/streamlit_app.py
```

## What’s inside
- `data/` — synthetic sample dataset (`raw_hourly.csv`) + engineered features (`features.parquet`).
- `src/data_prep.py` — feature engineering (lags, rolling stats, calendar, merges).
- `src/train_lgbm.py` — trains global LightGBM regressor; saves model & metrics.
- `src/evaluate.py` — evaluates MAE/RMSE/WAPE and SHAP-based feature importance (if available).
- `dashboards/streamlit_app.py` — interactive executive dashboard (forecasts, error KPIs, feature importances).
- `docs/` — architecture and user guide for stakeholders.
- `.vscode/` — preconfigured launch configs and editor settings.

## Data schema
Raw hourly input (`data/raw_hourly.csv`):
- `datetime` (UTC or SA local), `province`, `town`, `population`, `demand_mwh`
- `temp_c`, `humidity`, `wind_speed`, `load_shedding_stage`

Engineered features (`data/features.parquet`):
- target: `demand_mwh`
- lags: `lag_1h`, `lag_24h`, `lag_168h`
- rolling: `roll_mean_24h`, `roll_std_7d`
- calendar: `hour`, `dayofweek`, `is_weekend`, `holiday_flag`, `month`
- categorical keys: `province`, `town`
- static: `population`
- exogenous: weather, `load_shedding_stage`

## Notes
- This is a **global model** across towns; categorical keys let small towns borrow strength.
- For production, wire retraining via CI and add data quality checks.
