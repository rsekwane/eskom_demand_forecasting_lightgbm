import json
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from utils import train_test_time_split

FEAT_PATH = "data/features.parquet"
MODEL_PATH = "models/lgbm_model.txt"

def main():
    df = pd.read_parquet(FEAT_PATH)
    train_df, test_df = train_test_time_split(df, dt_col="datetime", test_days=14)

    y_test = test_df["demand_mwh"]
    X_test = test_df.drop(columns=["datetime","demand_mwh"])

    model = lgb.Booster(model_file=MODEL_PATH)
    preds = model.predict(X_test, num_iteration=model.best_iteration)

    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds, squared=False)
    wape = (abs(y_test - preds).sum() / y_test.sum()) * 100
    by_town = test_df.assign(pred=preds).groupby("town").apply(
        lambda g: pd.Series({
            "MAE": np.mean(np.abs(g["demand_mwh"] - g["pred"])),
            "RMSE": np.sqrt(np.mean((g["demand_mwh"] - g["pred"])**2)),
            "WAPE_percent": 100 * np.sum(np.abs(g["demand_mwh"] - g["pred"])) / np.sum(g["demand_mwh"])
        })
    ).reset_index()

    results = {
        "overall": {"MAE": float(mae), "RMSE": float(rmse), "WAPE_percent": float(wape)},
        "by_town": by_town.to_dict(orient="records")
    }
    with open("models/eval_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["overall"], indent=2))

    # Optional: SHAP (if installed)
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        # Save mean absolute SHAP values
        shap_df = pd.DataFrame({
            "feature": X_test.columns,
            "mean_abs_shap": np.mean(np.abs(shap_values), axis=0)
        }).sort_values("mean_abs_shap", ascending=False)
        shap_df.to_csv("models/shap_importance.csv", index=False)
        print("Saved SHAP importance to models/shap_importance.csv")
    except Exception as e:
        print(f"SHAP not available or failed: {e}")

if __name__ == "__main__":
    main()
