import pandas as pd
import numpy as np

SA_PUBLIC_HOLIDAYS_2025 = {
    "2025-01-01", "2025-03-21", "2025-04-18", "2025-04-21",
    "2025-04-27", "2025-05-01", "2025-06-16", "2025-08-09",
    "2025-09-24", "2025-12-16", "2025-12-25", "2025-12-26"
}

def add_calendar_features(df, dt_col="datetime"):
    df[dt_col] = pd.to_datetime(df[dt_col])
    df["hour"] = df[dt_col].dt.hour
    df["dayofweek"] = df[dt_col].dt.dayofweek
    df["month"] = df[dt_col].dt.month
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["holiday_flag"] = df[dt_col].dt.date.astype(str).isin(SA_PUBLIC_HOLIDAYS_2025).astype(int)
    return df

def add_lag_roll_features(df, group_cols=["province","town"], target="demand_mwh"):
    df = df.sort_values(["province","town","datetime"]).copy()
    for lag in [1, 24, 168]:
        df[f"lag_{lag}h"] = df.groupby(group_cols)[target].shift(lag)

    df["roll_mean_24h"] = df.groupby(group_cols)[target].rolling(window=24, min_periods=1).mean().reset_index(level=group_cols, drop=True)
    df["roll_std_7d"] = df.groupby(group_cols)[target].rolling(window=24*7, min_periods=24).std().reset_index(level=group_cols, drop=True)
    return df

def train_test_time_split(df, dt_col="datetime", test_days=14):
    df = df.sort_values(dt_col)
    max_dt = pd.to_datetime(df[dt_col]).max()
    cutoff = max_dt - pd.Timedelta(days=test_days)
    train = df[df[dt_col] <= cutoff]
    test = df[df[dt_col] > cutoff]
    return train, test
