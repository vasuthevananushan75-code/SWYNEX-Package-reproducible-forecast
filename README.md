# SWYNEX - Package Reproducible Forecast

## Internship
Machine Learning Internship - Task 4

## Objective
Build a reproducible demand forecasting package
using fixed input data and saved model configuration.

## Models
- Last Value
- Moving Average (7 observations)

## Forecast Configuration
Stored in model_config.json.

- Forecast origin: 2026-02-12
- Forecast horizon: 11 days
- Frequency: Daily
- SKUs: 3

## Main Deliverables
- Reproducible forecast CSV
- Model configuration JSON
- Run metadata JSON
- Python forecasting script
- Validation report
- Assumptions and documentation

## Reproducibility
Run the same Python script using the same input
and configuration to reproduce the forecast.

SHA256 output comparison confirmed identical results.

## Validation
Four validation cases passed:
1. Normal input
2. Empty input
3. Negative demand
4. Reproducibility

## How to Run

Install dependencies:

pip install -r requirements.txt

Generate forecast:

python src/reproduce_forecast.py

Run validation:

python src/validation.py

## Project Structure
- data/raw: Original input data
- data/processed: Validation results
- src: Python scripts
- outputs/forecasts: Forecast and metadata
- model_config.json: Saved configuration
- assumptions.md: Decisions and limitations

## Author
Vasuthevan Anushan

## Disclaimer
This project uses synthetic educational data.
