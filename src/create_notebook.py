import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell("""
# SWYNEX Machine Learning Internship
## Task 3 – Compare Forecast Errors

**Project:** Simulated Demand Forecasting

**Author:** Vasuthevan Anushan

Objective: Compare Last Value and 7-Day Moving Average
using MAE, RMSE, MAPE and Forecast Bias.
"""))

cells.append(nbf.v4.new_markdown_cell("## 1. Import Libraries and Load Data"))

cells.append(nbf.v4.new_code_cell("""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RAW = Path("../data/raw")
OUT = Path("../data/processed")
CHARTS = Path("../outputs/charts")

actual = pd.read_csv(RAW / "practice-data.csv")
pred = pd.read_csv(RAW / "baseline_predictions.csv")

actual["date"] = pd.to_datetime(actual["date"])
pred["date"] = pd.to_datetime(pred["date"])

df = pred.merge(
    actual[["date", "sku", "promotion"]],
    on=["date", "sku"],
    how="left"
)

print("Actual records:", len(actual))
print("Predictions:", len(pred))
print("Missing actual:", df["actual_units"].isna().sum())

display(df.head())
"""))

cells.append(nbf.v4.new_markdown_cell("## 2. Calculate Forecast Errors"))

cells.append(nbf.v4.new_code_cell("""
valid = df.dropna(subset=["actual_units"]).copy()

methods = {
    "Last Value": "last_value_prediction",
    "Moving Average 7": "moving_average_prediction"
}

frames = []

for method, col in methods.items():
    temp = valid.copy()
    temp["method"] = method
    temp["error"] = temp[col] - temp["actual_units"]
    temp["absolute_error"] = temp["error"].abs()
    temp["squared_error"] = temp["error"] ** 2
    temp["ape"] = (
        temp["absolute_error"] /
        temp["actual_units"].abs().replace(0, np.nan)
    ) * 100
    frames.append(temp)

errors = pd.concat(frames, ignore_index=True)
display(errors.head())
"""))

cells.append(nbf.v4.new_markdown_cell("## 3. Overall Error Comparison"))

cells.append(nbf.v4.new_code_cell("""
overall = errors.groupby("method").agg(
    observations=("actual_units", "count"),
    MAE=("absolute_error", "mean"),
    RMSE=("squared_error", lambda x: np.sqrt(x.mean())),
    MAPE=("ape", "mean"),
    Bias=("error", "mean")
).reset_index()

display(overall.round(3))
"""))

cells.append(nbf.v4.new_markdown_cell("## 4. SKU-wise Error Comparison"))

cells.append(nbf.v4.new_code_cell("""
sku_metrics = errors.groupby(["sku", "method"]).agg(
    MAE=("absolute_error", "mean"),
    RMSE=("squared_error", lambda x: np.sqrt(x.mean())),
    MAPE=("ape", "mean"),
    Bias=("error", "mean")
).reset_index()

display(sku_metrics.round(3))
"""))

cells.append(nbf.v4.new_markdown_cell("## 5. Promotion Error Analysis"))

cells.append(nbf.v4.new_code_cell("""
promotion_metrics = errors.dropna(subset=["promotion"]).groupby(
    ["promotion", "method"]
).agg(
    observations=("actual_units", "count"),
    MAE=("absolute_error", "mean"),
    RMSE=("squared_error", lambda x: np.sqrt(x.mean()))
).reset_index()

display(promotion_metrics.round(3))
"""))

cells.append(nbf.v4.new_markdown_cell("## 6. Visualizations"))

cells.append(nbf.v4.new_code_cell("""
overall.plot(x="method", y="MAE", kind="bar", legend=False)
plt.title("Overall MAE Comparison")
plt.ylabel("MAE")
plt.tight_layout()
plt.show()

sku_pivot = sku_metrics.pivot(
    index="sku", columns="method", values="MAE"
)
sku_pivot.plot(kind="bar")
plt.title("SKU-wise MAE Comparison")
plt.ylabel("MAE")
plt.tight_layout()
plt.show()

promo_pivot = promotion_metrics.pivot(
    index="promotion", columns="method", values="MAE"
)
promo_pivot.plot(kind="bar")
plt.title("Promotion-wise MAE Comparison")
plt.ylabel("MAE")
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 7. Missing Observations

Two records have missing actual demand:

- SKU-02: 2026-02-23
- SKU-03: 2026-02-23

These records were excluded from error calculations.
No artificial values were introduced.
"""))

cells.append(nbf.v4.new_markdown_cell("""
## 8. Conclusions

Moving Average achieved lower overall MAE, RMSE and MAPE
than Last Value.

Moving Average performed better for SKU-01 and SKU-02.
Last Value achieved slightly lower MAE for SKU-03.

Promotion records showed higher MAE for both methods.
This is an association, not proof of causation.

The dataset is synthetic and the evaluation sample is small.
"""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    }
}

path = Path("notebooks/forecast_error_analysis.ipynb")
nbf.write(nb, path)

print("Notebook created:", path)
print("Total cells:", len(cells))
