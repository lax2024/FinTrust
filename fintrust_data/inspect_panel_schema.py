
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

PANEL = ROOT / "data/processed/nse_eq_top500_2010_2025.parquet"
REPORT = ROOT / "reports/day1/panel_schema.json"

df = pd.read_parquet(PANEL)

print("\nPANEL SHAPE")
print(df.shape)

print("\nCOLUMN NAMES AND DATA TYPES")
for column, dtype in df.dtypes.items():
    print(f"{column}: {dtype}")

print("\nFIRST FIVE ROWS")
print(df.head().to_string())

print("\nMISSING VALUES")
print(df.isna().sum().to_string())

print("\nDATE RANGE")
print(df["date"].min(), "to", df["date"].max())

print("\nIDENTITY STATUS")
print(df["identity_status"].value_counts(dropna=False))

schema = {
    "rows": int(len(df)),
    "columns": int(len(df.columns)),
    "column_types": {
        col: str(dtype)
        for col, dtype in df.dtypes.items()
    },
    "missing_values": {
        col: int(count)
        for col, count in df.isna().sum().items()
    },
    "date_min": str(df["date"].min()),
    "date_max": str(df["date"].max()),
    "identity_status": {
        str(key): int(value)
        for key, value in
        df["identity_status"].value_counts(dropna=False).items()
    }
}

REPORT.parent.mkdir(parents=True, exist_ok=True)

with open(REPORT, "w") as f:
    json.dump(schema, f, indent=4)

print("\nSchema report saved:", REPORT)
