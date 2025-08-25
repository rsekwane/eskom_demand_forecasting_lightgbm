# System Architecture & Modeling Notes

## Overview
We forecast town-level electricity demand using a **global LightGBM regressor** trained on engineered
time-series features. The pipeline:
1. Ingest raw hourly data (demand, weather, population, load-shedding stage).
2. Engineer lags, rolling statistics, calendar & holiday features, and spatial keys.
3. Train LightGBM with early stopping on a time-ordered validation split.
4. Evaluate with MAE/RMSE/WAPE and produce executive-friendly dashboards.

## Why a Global Model?
- Better data efficiency across many towns.
- Handles sparse towns by sharing statistical strength via categorical embeddings/partitions.
- Easier maintenance and drift monitoring.

## Hierarchical Reconciliation (optional)
Train at town level and reconcile to province/national using MinT (outside scope in this baseline).

## Probabilistic Extensions
Switch objective to quantile regression to produce P10/P50/P90 forecasts for planning reserves.
