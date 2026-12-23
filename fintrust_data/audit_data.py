
from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "tejhq"
REPORT_DIR = ROOT / "reports" / "day1"

REQUIRED_COLUMNS = [
    "date", "symbol", "series",
    "open", "high", "low", "close",
    "volume", "turnover"
]


def audit_year(year):
    raw_path = RAW_DIR / "nse" / f"year={year}" / f"nse_{year}.parquet"
    adjusted_path = RAW_DIR / "prices_adjusted" / f"nse_{year}.parquet"

    print(f"\n{'=' * 55}")
    print(f"AUDITING YEAR {year}")
    print("=" * 55)

    raw = pd.read_parquet(raw_path)
    adjusted = pd.read_parquet(adjusted_path)

    results = {
        "year": year,
        "raw_rows": len(raw),
        "adjusted_rows": len(adjusted),
        "raw_columns": list(raw.columns),
        "adjusted_columns": list(adjusted.columns),
    }

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in raw.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns in {year}: {missing_columns}"
        )

    key_columns = ["date", "symbol", "series"]

    results["missing_required_values"] = int(
        raw[REQUIRED_COLUMNS].isna().any(axis=1).sum()
    )

    results["duplicate_keys"] = int(
        raw.duplicated(key_columns).sum()
    )

    results["invalid_nonpositive_prices"] = int(
        (
            (raw[["open", "high", "low", "close"]] <= 0)
            .any(axis=1)
        ).sum()
    )

    results["negative_volume"] = int(
        (raw["volume"] < 0).sum()
    )

    results["negative_turnover"] = int(
        (raw["turnover"] < 0).sum()
    )

    results["invalid_ohlc"] = int(
        (
            (raw["high"] < raw[["open", "close", "low"]].max(axis=1))
            | (raw["low"] > raw[["open", "close", "high"]].min(axis=1))
        ).sum()
    )

    raw_keys = set(
        map(tuple, raw[key_columns].astype(str).to_numpy())
    )

    adjusted_keys = set(
        map(tuple, adjusted[key_columns].astype(str).to_numpy())
    )

    results["raw_adjusted_key_mismatches"] = len(
        raw_keys.symmetric_difference(adjusted_keys)
    )

    if "adj_close" in adjusted.columns:
        expected = (
            adjusted["close"] *
            adjusted["adj_factor_cumulative"]
        )

        difference = (
            adjusted["adj_close"] - expected
        ).abs()

        results["adjustment_formula_mismatches"] = int(
            (difference > 1e-6).sum()
        )

    results["date_min"] = str(raw["date"].min())
    results["date_max"] = str(raw["date"].max())

    results["symbols"] = int(raw["symbol"].nunique())

    results["series_counts"] = {
        str(k): int(v)
        for k, v in raw["series"].value_counts().items()
    }

    for key, value in results.items():
        if key not in ["raw_columns", "adjusted_columns"]:
            print(f"{key}: {value}")

    return results


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for year in range(2010, 2026):
        result = audit_year(year)
        all_results.append(result)

    output_path = REPORT_DIR / "data_quality_audit.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=2)

    print("\n" + "=" * 55)
    print("AUDIT FINISHED")
    print("=" * 55)
    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
