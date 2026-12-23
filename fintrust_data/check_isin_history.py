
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

for col in ["date", "rebalance_date"]:
    panel[col] = pd.to_datetime(panel[col])

m = panel[panel["isin_mismatch"]].copy()

print("Mismatch observations:", len(m))

# Check daily price ISIN against symbol history.
daily = m.merge(
    history[
        ["symbol", "isin", "valid_from", "valid_to"]
    ].rename(
        columns={
            "isin": "history_daily_isin",
            "valid_from": "history_daily_from",
            "valid_to": "history_daily_to"
        }
    ),
    on="symbol",
    how="left"
)

daily = daily[
    (daily["date"] >= daily["history_daily_from"])
    & (daily["date"] <= daily["history_daily_to"])
].copy()

daily["price_matches_history"] = (
    daily["isin"] == daily["history_daily_isin"]
)

# Check universe ISIN against history on rebalance date.
snapshot = m.merge(
    history[
        ["symbol", "isin", "valid_from", "valid_to"]
    ].rename(
        columns={
            "isin": "history_snapshot_isin",
            "valid_from": "history_snapshot_from",
            "valid_to": "history_snapshot_to"
        }
    ),
    on="symbol",
    how="left"
)

snapshot = snapshot[
    (
        snapshot["rebalance_date"]
        >= snapshot["history_snapshot_from"]
    )
    & (
        snapshot["rebalance_date"]
        <= snapshot["history_snapshot_to"]
    )
].copy()

snapshot["universe_matches_history"] = (
    snapshot["universe_isin"]
    == snapshot["history_snapshot_isin"]
)

print("\nDAILY PRICE IDENTITY CHECK")
print(daily["price_matches_history"].value_counts(dropna=False))

print("\nUNIVERSE SNAPSHOT IDENTITY CHECK")
print(
    snapshot["universe_matches_history"]
    .value_counts(dropna=False)
)

print("\nDAILY PRICE MISMATCH EXAMPLES")
print(
    daily.loc[
        ~daily["price_matches_history"],
        ["date", "symbol", "isin", "history_daily_isin"]
    ].head(20).to_string(index=False)
)

print("\nSNAPSHOT MISMATCH EXAMPLES")
print(
    snapshot.loc[
        ~snapshot["universe_matches_history"],
        [
            "rebalance_date",
            "symbol",
            "universe_isin",
            "history_snapshot_isin"
        ]
    ].head(20).to_string(index=False)
)

print("\nDIAGNOSTIC COMPLETE")
