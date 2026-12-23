
from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "tejhq"
REPORTS = ROOT / "reports" / "day1"


def main():
    universe = pd.read_parquet(
        RAW / "universe" / "nse_liquid.parquet"
    )

    history = pd.read_parquet(
        RAW / "symbol_history" / "nse.parquet"
    )

    universe["rebalance_date"] = pd.to_datetime(
        universe["rebalance_date"]
    )
    universe["valid_to"] = pd.to_datetime(
        universe["valid_to"]
    )

    history["valid_from"] = pd.to_datetime(
        history["valid_from"]
    )
    history["valid_to"] = pd.to_datetime(
        history["valid_to"]
    )

    print("\nUNIVERSE TIMING AUDIT")
    print("=" * 55)

    # Snapshot cadence
    dates = sorted(universe["rebalance_date"].unique())

    gaps = pd.Series(dates).diff().dt.days.dropna()

    print("\nREBALANCE SNAPSHOTS")
    print("Number of dates:", len(dates))
    print("First:", dates[0])
    print("Last:", dates[-1])
    print("Median gap in calendar days:", gaps.median())
    print("Minimum gap:", gaps.min())
    print("Maximum gap:", gaps.max())

    # Membership validity
    universe["validity_days"] = (
        universe["valid_to"] - universe["rebalance_date"]
    ).dt.days

    print("\nMEMBERSHIP VALIDITY")
    print(universe["validity_days"].describe().to_string())

    # Monthly membership changes
    universe["month"] = (
        universe["rebalance_date"].dt.to_period("M")
    )

    monthly = (
        universe.sort_values("rebalance_date")
        .drop_duplicates(["month", "symbol"])
    )

    print("\nUNIQUE SYMBOLS ACROSS SNAPSHOTS:",
          universe["symbol"].nunique())

    print("SYMBOL HISTORY RECORDS:", len(history))

    # Check if universe symbols appear in symbol history
    universe_symbols = set(universe["symbol"].dropna())
    history_symbols = set(history["symbol"].dropna())

    print("\nSYMBOL HISTORY COVERAGE")
    print("Universe symbols:", len(universe_symbols))
    print("Symbols found in history:",
          len(universe_symbols & history_symbols))
    print("Symbols missing from history:",
          len(universe_symbols - history_symbols))

    results = {
        "rebalance_dates": len(dates),
        "first_rebalance": str(dates[0]),
        "last_rebalance": str(dates[-1]),
        "median_gap_days": float(gaps.median()),
        "minimum_gap_days": int(gaps.min()),
        "maximum_gap_days": int(gaps.max()),
        "median_validity_days": float(
            universe["validity_days"].median()
        ),
        "universe_symbols": len(universe_symbols),
        "symbols_found_in_history": len(
            universe_symbols & history_symbols
        ),
        "symbols_missing_from_history": len(
            universe_symbols - history_symbols
        )
    }

    REPORTS.mkdir(parents=True, exist_ok=True)

    output = REPORTS / "universe_timing_audit.json"

    with output.open("w") as file:
        json.dump(results, file, indent=2)

    print("\nReport saved:", output)


if __name__ == "__main__":
    main()
