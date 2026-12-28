# Task 4 - Assumptions and Decisions

## Project
SWYNEX Machine Learning Internship
Package Reproducible Forecast

## Dataset
- Synthetic practice dataset.
- 160 original records.
- 3 SKUs.
- Daily frequency.
- Fields: date, sku, units, promotion.

## Forecast Configuration
Configuration is stored in model_config.json.

Forecast origin: 2026-02-12
Forecast horizon: 11 days.

Models:
1. Last Value
2. Moving Average (7 observations)

## Reproducibility
- Fixed input CSV.
- Saved JSON configuration.
- Deterministic Python forecasting script.
- SHA256 input fingerprint.
- SHA256 output comparison.

Repeated execution produced identical forecast output.

## Missing Values
Missing actual demand values were not artificially replaced.
The original input data was preserved.

## Validation
- T01: Normal input - PASS
- T02: Empty input - PASS
- T03: Negative demand - PASS
- T04: Reproducibility - PASS

## Limitations
- Simulated educational dataset.
- Only three SKUs.
- Short historical period.
- Forecasts are baseline estimates.
- No real-world demand conclusions can be made.
- No external data or production systems were used.

## Conclusion
A reproducible demand forecasting package was created
using fixed input data and a saved model configuration.

All four validation cases passed.
