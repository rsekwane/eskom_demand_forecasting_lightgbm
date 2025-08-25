import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import lightgbm as lgb

st.set_page_config(page_title="Eskom Demand Forecast — Executive Dashboard", layout="wide")

st.title("⚡ Eskom Demand Forecast — Executive Dashboard")

# Load data & model
feats = pd.read_parquet("data/features.parquet")
model = lgb.Booster(model_file="models/lgbm_model.txt")

# Sidebar filters
towns = sorted(feats["town"].unique())
town = st.sidebar.selectbox("Select Town", towns, index=0)
days_back = st.sidebar.slider("Days to show", min_value=3, max_value=30, value=14, step=1)

# Filter
feats = feats.sort_values("datetime")
end_dt = feats["datetime"].max()
start_dt = end_dt - pd.Timedelta(days=days_back)

subset = feats[(feats["town"] == town) & (feats["datetime"] >= start_dt)]
X = subset.drop(columns=["datetime","demand_mwh"])
y = subset["demand_mwh"]
subset = subset.copy()
subset["pred"] = model.predict(X, num_iteration=model.best_iteration)

# KPIs
mae = np.mean(np.abs(y - subset["pred"]))
rmse = np.sqrt(np.mean((y - subset["pred"])**2))
wape = 100 * np.sum(np.abs(y - subset["pred"])) / np.sum(y)

c1, c2, c3 = st.columns(3)
c1.metric("MAE (MWh)", f"{mae:,.1f}")
c2.metric("RMSE (MWh)", f"{rmse:,.1f}")
c3.metric("WAPE (%)", f"{wape:,.2f}%")

# Plot
fig = px.line(subset, x="datetime", y=["demand_mwh","pred"], labels={"value":"MWh","datetime":"DateTime"}, title=f"Actual vs Forecast — {town}")
st.plotly_chart(fig, use_container_width=True)

# Feature importance (gain)
try:
    imp = pd.read_csv("models/feature_importance.csv")
    fig2 = px.bar(imp.head(20), x="gain_importance", y="feature", orientation="h", title="Top 20 Features (Gain)")
    st.plotly_chart(fig2, use_container_width=True)
except Exception as e:
    st.info("Train the model first to show feature importance (run src/train_lgbm.py).")

# Town comparison table (last day)
last_day = feats["datetime"].max().date()
last_subset = feats[feats["datetime"].dt.date == last_day]
last_subset = last_subset.copy()
X_last = last_subset.drop(columns=["datetime","demand_mwh"])
last_subset["pred"] = model.predict(X_last, num_iteration=model.best_iteration)
town_kpis = last_subset.groupby("town").apply(lambda g: pd.Series({
    "MAE": np.mean(np.abs(g["demand_mwh"] - g["pred"])),
    "RMSE": np.sqrt(np.mean((g["demand_mwh"] - g["pred"])**2)),
    "WAPE_%": 100 * np.sum(np.abs(g["demand_mwh"] - g["pred"])) / np.sum(g["demand_mwh"])
})).reset_index().sort_values("WAPE_%")
st.subheader(f"Town KPIs — {last_day}")
st.dataframe(town_kpis)

st.caption("Note: Synthetic sample data for demo; replace with real Eskom datasets for production.")
