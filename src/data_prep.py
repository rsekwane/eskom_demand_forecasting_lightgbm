import pandas as pd
import numpy as np
from utils import add_calendar_features, add_lag_roll_features

RAW_PATH = "data/raw_hourly.csv"
FEAT_PATH = "data/features.parquet"

def main():
    df = pd.read_csv(RAW_PATH)
    df = add_calendar_features(df, dt_col="datetime")
    df = add_lag_roll_features(df, group_cols=["province","town"], target="demand_mwh")

    # Drop rows with NA from initial lags
    df = df.dropna().reset_index(drop=True)

    # Save as parquet for speed
    df.to_parquet(FEAT_PATH, index=False)
    print(f"Saved engineered features to {FEAT_PATH}. Rows: {len(df)}")

if __name__ == "__main__":
    main()
