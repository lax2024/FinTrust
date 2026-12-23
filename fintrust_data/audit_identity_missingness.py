
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "tejhq"

panel = pd.read_parquet(
    ROOT / "data" / "processed" /
    "nse_eq_top500_2010_2025.parquet"
)

history = pd.read_parquet(
    RAW / "symbol_history" / "nse.parquet"
)

for col in ["date", "rebalance_date"]:
    panel[col] = pd.to_datetime(panel[col])

for col in ["valid_from", "valid_to"]:
    history[col] = pd.to_datetime(history[col])

# Normalize identifiers.
for col in ["isin", "universe_isin"]:
    panel[col] = panel[col].fillna("").astype(str).str.strip()

history["isin"] = history["isin"].fillna("").astype(str).str.strip()

print("\nMISSING IDENTIFIER COUNTS")

print("Missing daily ISIN:", (panel["isin"] == "").sum())
print("Missing universe ISIN:", (panel["universe_isin"] == "").sum())

print("\nMISSING IDENTIFIERS BY YEAR")

panel["year"] = panel["date"].dt.year

print(
    panel.groupby("year").agg(
        rows=("symbol", "size"),
        missing_daily_isin=("isin", lambda x: (x == "").sum()),
        missing_universe_isin=(
            "universe_isin",
            lambda x: (x == "").sum()
        ),
        identity_unvalidated=("identity_validated", lambda x: (~x).sum())
    ).to_string()
)

# Check whether a history interval covers the actual trading date.
coverage = panel[
    ["date", "symbol"]
].merge(
    history[["symbol", "valid_from", "valid_to", "isin"]],
    on="symbol",
    how="left"
)

coverage = coverage[
    (coverage["date"] >= coverage["valid_from"])
    & (coverage["date"] <= coverage["valid_to"])
]

covered_keys = set(zip(coverage["date"], coverage["symbol"]))

panel["history_interval_covered"] = [
    (date, symbol) in covered_keys
    for date, symbol in zip(panel["date"], panel["symbol"])
]

print("\nHISTORICAL INTERVAL COVERAGE")
print(
    panel.groupby("year")["history_interval_covered"]
    .agg(["sum", "count"])
    .to_string()
)

print("\nSYMBOLS WITHOUT ANY HISTORY")

history_symbols = set(history["symbol"].dropna().unique())

missing_symbols = sorted(
    set(panel["symbol"]) - history_symbols
)

print("Count:", len(missing_symbols))
print(missing_symbols)

print("\nAUDIT COMPLETE")
