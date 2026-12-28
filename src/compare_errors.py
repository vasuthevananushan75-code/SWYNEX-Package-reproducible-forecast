import pandas as pd
import numpy as np
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

actual = pd.read_csv(RAW / "practice-data.csv")
pred = pd.read_csv(RAW / "baseline_predictions.csv")

actual["date"] = pd.to_datetime(actual["date"])
pred["date"] = pd.to_datetime(pred["date"])

# Merge without discarding missing observations
df = pred.merge(
    actual[["date", "sku", "promotion"]],
    on=["date", "sku"],
    how="left",
    validate="one_to_one"
)

methods = {
    "Last Value": "last_value_prediction",
    "Moving Average 7": "moving_average_prediction"
}

# Separate records with known actual demand
valid = df.dropna(subset=["actual_units"]).copy()
missing = df[df["actual_units"].isna()].copy()

records = []

for method, column in methods.items():
    temp = valid.copy()
    temp["method"] = method
    temp["error"] = temp[column] - temp["actual_units"]
    temp["absolute_error"] = temp["error"].abs()
    temp["squared_error"] = temp["error"] ** 2
    temp["absolute_percentage_error"] = (
        temp["absolute_error"] /
        temp["actual_units"].abs().replace(0, np.nan)
    ) * 100
    records.append(temp)

errors = pd.concat(records, ignore_index=True)

# Overall comparison
overall = errors.groupby("method").agg(
    observations=("actual_units", "count"),
    MAE=("absolute_error", "mean"),
    RMSE=("squared_error", lambda x: np.sqrt(x.mean())),
    MAPE=("absolute_percentage_error", "mean"),
    Bias=("error", "mean")
).reset_index()

# SKU comparison
sku_metrics = errors.groupby(["sku", "method"]).agg(
    observations=("actual_units", "count"),
    MAE=("absolute_error", "mean"),
    RMSE=("squared_error", lambda x: np.sqrt(x.mean())),
    MAPE=("absolute_percentage_error", "mean"),
    Bias=("error", "mean")
).reset_index()

# Promotion analysis: only known promotion records
promotion_data = errors.dropna(subset=["promotion"]).copy()

promotion_metrics = promotion_data.groupby(
    ["promotion", "method"]
).agg(
    observations=("actual_units", "count"),
    MAE=("absolute_error", "mean"),
    RMSE=("squared_error", lambda x: np.sqrt(x.mean())),
    MAPE=("absolute_percentage_error", "mean"),
    Bias=("error", "mean")
).reset_index()

# Save outputs
overall.to_csv(OUT / "overall_error_comparison.csv", index=False)
sku_metrics.to_csv(OUT / "sku_error_comparison.csv", index=False)
promotion_metrics.to_csv(OUT / "promotion_error_comparison.csv", index=False)
errors.to_csv(OUT / "detailed_forecast_errors.csv", index=False)

missing.to_csv(OUT / "missing_actual_records.csv", index=False)

print("\n========== OVERALL ERROR COMPARISON ==========")
print(overall.round(3).to_string(index=False))

print("\n========== SKU ERROR COMPARISON ==========")
print(sku_metrics.round(3).to_string(index=False))

print("\n========== PROMOTION ERROR COMPARISON ==========")
print(promotion_metrics.round(3).to_string(index=False))

print("\n========== MISSING OBSERVATIONS ==========")
print("Missing actual demand:", len(missing))
print("Missing promotion:", missing["promotion"].isna().sum())
print("No missing values were invented.")

print("\nFORECAST ERROR ANALYSIS COMPLETED!")
