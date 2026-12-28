import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA = Path("data/processed")
OUT = Path("outputs/charts")
OUT.mkdir(parents=True, exist_ok=True)

# 1. Overall MAE comparison
overall = pd.read_csv(DATA / "overall_error_comparison.csv")

plt.figure(figsize=(8, 5))
plt.bar(overall["method"], overall["MAE"])
plt.title("Overall Forecast MAE Comparison")
plt.ylabel("MAE")
plt.tight_layout()
plt.savefig(OUT / "overall_mae_comparison.png", dpi=300)
plt.close()

# 2. SKU-wise MAE comparison
sku = pd.read_csv(DATA / "sku_error_comparison.csv")
pivot = sku.pivot(index="sku", columns="method", values="MAE")

pivot.plot(kind="bar", figsize=(9, 5))
plt.title("SKU-wise Forecast MAE Comparison")
plt.ylabel("MAE")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUT / "sku_mae_comparison.png", dpi=300)
plt.close()

# 3. Promotion comparison
promo = pd.read_csv(DATA / "promotion_error_comparison.csv")
promo["promotion_label"] = promo["promotion"].map({
    0: "No Promotion",
    1: "Promotion"
})

pivot = promo.pivot(
    index="promotion_label",
    columns="method",
    values="MAE"
)

pivot.plot(kind="bar", figsize=(9, 5))
plt.title("Forecast MAE: Promotion vs Non-Promotion")
plt.ylabel("MAE")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUT / "promotion_mae_comparison.png", dpi=300)
plt.close()

print("All 3 comparison charts created successfully!")
