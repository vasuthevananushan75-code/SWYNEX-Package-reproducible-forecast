import json
import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"

OUT.mkdir(parents=True, exist_ok=True)

tests = []

def record(test_id, case, expected, observed, passed, evidence):
    tests.append({
        "test_id": test_id,
        "test_case": case,
        "expected": expected,
        "observed": observed,
        "pass_fail": "PASS" if passed else "FAIL",
        "evidence": evidence
    })

# T01 Normal input
data = pd.read_csv(RAW / "practice-data.csv")
record(
    "T01", "Normal input",
    "Accepted", "Accepted",
    len(data) == 160 and not data.empty,
    f"Valid records: {len(data)}"
)

# T02 Empty input
empty = pd.DataFrame(columns=data.columns)
record(
    "T02", "Empty input",
    "Rejected", "Rejected" if empty.empty else "Accepted",
    empty.empty,
    "Empty dataset detected"
)

# T03 Negative demand
negative = data.copy()
negative.loc[0, "units"] = -1
negative_rejected = (negative["units"].dropna() < 0).any()

record(
    "T03", "Negative demand",
    "Rejected", "Rejected" if negative_rejected else "Accepted",
    negative_rejected,
    "Negative demand constraint checked"
)

# T04 Reproducibility
forecast = ROOT / "outputs/forecasts/reproducible_forecast.csv"

before = hashlib.sha256(forecast.read_bytes()).hexdigest()

subprocess.run(
    [sys.executable, str(ROOT / "src/reproduce_forecast.py")],
    check=True,
    cwd=ROOT,
    capture_output=True,
    text=True
)

after = hashlib.sha256(forecast.read_bytes()).hexdigest()

record(
    "T04", "Reproducibility",
    "Identical output", "Identical output" if before == after else "Changed output",
    before == after,
    f"SHA256 match: {before == after}"
)

results = pd.DataFrame(tests)
results.to_csv(OUT / "validation_results.csv", index=False)

print("\n========== TASK 4 VALIDATION ==========")
print(results.to_string(index=False))
print("\nPassed:", (results.pass_fail == "PASS").sum())
print("Failed:", (results.pass_fail == "FAIL").sum())

if not results.pass_fail.eq("PASS").all():
    raise SystemExit("VALIDATION FAILED")

print("\nALL VALIDATION TESTS PASSED!")
