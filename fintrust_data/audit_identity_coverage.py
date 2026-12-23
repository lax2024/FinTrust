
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

for col in ["valid_from", "valid_to"]:
    history[col] = pd.to_datetime(history[col])

history_symbols = set(history["symbol"].dropna().unique())

panel["has_symbol_history"] = panel["symbol"].isin(
    history_symbols
)

# Identify observations that failed daily identity validation.
daily_failed = panel[
    ~panel["daily_identity_validated"]
].copy()

# Identify observations that failed snapshot identity validation.
snapshot_failed = panel[
    ~panel["snapshot_identity_validated"]
].copy()

print("\nTOTAL PANEL ROWS:", len(panel))

print("\nSYMBOL HISTORY COVERAGE")
print("Symbols in panel:", panel["symbol"].nunique())
print("Symbols in history:", len(history_symbols))
print(
    "Panel symbols without history:",
    panel.loc[
        ~panel["has_symbol_history"], "symbol"
    ].nunique()
)

print("\nDAILY IDENTITY FAILURES:", len(daily_failed))
print(
    "Daily failures without symbol history:",
    (~daily_failed["has_symbol_history"]).sum()
)
print(
    "Daily failures with symbol history:",
    daily_failed["has_symbol_history"].sum()
)

print("\nSNAPSHOT IDENTITY FAILURES:", len(snapshot_failed))
print(
    "Snapshot failures without symbol history:",
    (~snapshot_failed["has_symbol_history"]).sum()
)
print(
    "Snapshot failures with symbol history:",
    snapshot_failed["has_symbol_history"].sum()
)

print("\nDAILY FAILURE EXAMPLES")

print(
    daily_failed[
        [
            "date",
            "symbol",
            "isin",
            "has_symbol_history"
        ]
    ].head(20).to_string(index=False)
)

print("\nSNAPSHOT FAILURE EXAMPLES")

print(
    snapshot_failed[
        [
            "date",
            "symbol",
            "rebalance_date",
            "universe_isin",
            "has_symbol_history"
        ]
    ].head(20).to_string(index=False)
)

print("\nUNVALIDATED OBSERVATIONS BY YEAR")

unvalidated = panel[~panel["identity_validated"]].copy()

print(
    unvalidated.groupby(
        unvalidated["date"].dt.year
    ).size().to_string()
)

print("\nIDENTITY COVERAGE AUDIT COMPLETE")
