import json
import hashlib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Load saved configuration
with open(ROOT / "model_config.json", "r", encoding="utf-8-sig") as f:
    config = json.load(f)

# Load fixed input
data_path = ROOT / "data" / "raw" / config["dataset"]
df = pd.read_csv(data_path)

df[config["date_column"]] = pd.to_datetime(df[config["date_column"]])
df[config["sku_column"]] = df[config["sku_column"]].astype(str)

# Validate input
required = [
    config["date_column"],
    config["sku_column"],
    config["target_column"],
    config["promotion_column"]
]

if df.empty:
    raise ValueError("Input dataset is empty")

if not set(required).issubset(df.columns):
    raise ValueError("Required columns are missing")

if df.duplicated([config["date_column"], config["sku_column"]]).any():
    raise ValueError("Duplicate date-SKU records found")

if (df[config["target_column"]].dropna() < 0).any():
    raise ValueError("Negative demand is not allowed")

# Sort chronologically
df = df.sort_values(
    [config["sku_column"], config["date_column"]]
)

origin = pd.Timestamp(config["forecast_origin"])
horizon = int(config["forecast_horizon"])

# Forecast output
results = []

for sku, group in df.groupby(config["sku_column"]):

    history = group[
        (group[config["date_column"]] <= origin)
        & group[config["target_column"]].notna()
    ].sort_values(config["date_column"])

    if history.empty:
        raise ValueError(f"No historical demand for {sku}")

    last_value = float(history[config["target_column"]].iloc[-1])

    for model in config["models"]:

        if model["method"] == "last_value":
            prediction = last_value

        elif model["method"] == "moving_average":
            window = int(model["window"])

            if len(history) < window:
                raise ValueError(f"Insufficient history for {sku}")

            prediction = float(
                history[config["target_column"]].tail(window).mean()
            )

        else:
            raise ValueError("Unknown forecasting method")

        for step in range(1, horizon + 1):

            forecast_date = origin + pd.Timedelta(days=step)

            results.append({
                "date": forecast_date,
                "sku": sku,
                "model": model["name"],
                "forecast_units": round(prediction, 4)
            })

forecast = pd.DataFrame(results)

# Save reproducible forecast
output = ROOT / "outputs" / "forecasts"
output.mkdir(parents=True, exist_ok=True)

forecast.to_csv(
    output / "reproducible_forecast.csv",
    index=False
)

# Record input fingerprint and configuration
input_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()

metadata = {
    "configuration": config,
    "input_file": config["dataset"],
    "input_sha256": input_hash,
    "forecast_rows": len(forecast),
    "forecast_file": "reproducible_forecast.csv"
}

with open(output / "run_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)

print("\n========== REPRODUCIBLE FORECAST ==========")
print(forecast.head(10).to_string(index=False))
print("\nTotal forecast rows:", len(forecast))
print("Input SHA256:", input_hash)
print("Forecast saved successfully!")
