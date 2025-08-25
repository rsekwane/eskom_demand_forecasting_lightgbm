import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from utils import train_test_time_split

FEAT_PATH = "data/features.parquet"
MODEL_PATH = "models/lgbm_model.txt"
METRICS_PATH = "models/metrics.json"
IMP_PATH = "models/feature_importance.csv"

CATEGORICALS = ["province","town"]
DROP_COLS = ["datetime", "demand_mwh"]

def main():
    df = pd.read_parquet(FEAT_PATH)
    train_df, test_df = train_test_time_split(df, dt_col="datetime", test_days=14)

    y_train = train_df["demand_mwh"]
    X_train = train_df.drop(columns=DROP_COLS)
    y_test = test_df["demand_mwh"]
    X_test = test_df.drop(columns=DROP_COLS)

    train_set = lgb.Dataset(X_train, label=y_train, categorical_feature=CATEGORICALS)
    valid_set = lgb.Dataset(X_test, label=y_test, categorical_feature=CATEGORICALS, reference=train_set)

    params = {
        "objective": "regression",
        "metric": ["mae", "rmse"],
        "learning_rate": 0.05,
        "num_leaves": 64,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbosity": -1
    }

    model = lgb.train(
        params,
        train_set,
        valid_sets=[train_set, valid_set],
        valid_names=["train","valid"],
        num_boost_round=2000,
        early_stopping_rounds=100
    )

    # Save model
    model.save_model(MODEL_PATH)
    print(f"Saved LightGBM model to {MODEL_PATH}")

    # Predict & metrics
    y_pred = model.predict(X_test, num_iteration=model.best_iteration)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred, squared=False)
    wape = (abs(y_test - y_pred).sum() / y_test.sum()) * 100

    metrics = {"MAE": float(mae), "RMSE": float(rmse), "WAPE_percent": float(wape)}
    import json, os
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics: {metrics} (saved to {METRICS_PATH})")

    # Feature importance
    imp = pd.DataFrame({
        "feature": X_train.columns,
        "gain_importance": model.feature_importance(importance_type="gain"),
        "split_importance": model.feature_importance(importance_type="split"),
    }).sort_values("gain_importance", ascending=False)
    imp.to_csv(IMP_PATH, index=False)
    print(f"Saved feature importance to {IMP_PATH}")

if __name__ == "__main__":
    main()
