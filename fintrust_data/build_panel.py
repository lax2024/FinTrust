
from pathlib import Path
import json

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "tejhq"
OUTPUT = ROOT / "data" / "processed"
REPORTS = ROOT / "reports" / "day1"

YEARS = range(2010, 2026)
START_DATE = pd.Timestamp("2010-01-01")
END_DATE = pd.Timestamp("2025-12-31")


# ============================================================
# 1. LOAD RAW NSE PRICES
# ============================================================

def load_prices():
    frames = []

    for year in YEARS:
        path = (
            RAW / "nse" / f"year={year}"
            / f"nse_{year}.parquet"
        )

        df = pd.read_parquet(path)

        df["date"] = pd.to_datetime(df["date"])
        df = df[df["series"] == "EQ"].copy()

        frames.append(df)

        print(f"Loaded {year}: {len(df):,} EQ rows")

    return pd.concat(frames, ignore_index=True)


# ============================================================
# 2. LOAD ADJUSTED PRICES
# ============================================================

def load_adjusted():
    frames = []

    for year in YEARS:
        path = RAW / "prices_adjusted" / f"nse_{year}.parquet"

        df = pd.read_parquet(
            path,
            columns=[
                "date",
                "symbol",
                "series",
                "adj_close",
                "adj_factor_cumulative"
            ]
        )

        df["date"] = pd.to_datetime(df["date"])
        df = df[df["series"] == "EQ"].copy()

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


# ============================================================
# 3. LOAD AND VALIDATE HISTORICAL UNIVERSE
# ============================================================

def load_universe():

    df = pd.read_parquet(
        RAW / "universe" / "nse_liquid.parquet"
    )

    df["rebalance_date"] = pd.to_datetime(
        df["rebalance_date"]
    )

    df["valid_to"] = pd.to_datetime(df["valid_to"])

    df = df[
        (df["rebalance_date"] <= END_DATE)
        & (df["valid_to"] >= START_DATE)
    ].copy()

    df["valid_to"] = df["valid_to"].clip(
        upper=END_DATE
    )

    if df["valid_to"].lt(df["rebalance_date"]).any():
        raise ValueError(
            "Invalid membership interval detected."
        )

    # Check overlapping membership intervals.
    df = df.sort_values(
        ["symbol", "rebalance_date", "valid_to"]
    ).reset_index(drop=True)

    previous_end = (
        df.groupby("symbol")["valid_to"].shift(1)
    )

    genuine_overlaps = (
        previous_end.notna()
        & (df["rebalance_date"] <= previous_end)
    )

    overlap_count = int(genuine_overlaps.sum())

    print(
        "Genuine overlapping membership intervals:",
        overlap_count
    )

    if overlap_count:
        print(
            df.loc[
                genuine_overlaps,
                ["symbol", "rebalance_date", "valid_to"]
            ].head(20).to_string(index=False)
        )

        raise ValueError(
            "Overlapping universe membership intervals found."
        )

    result = df[
        [
            "symbol",
            "rebalance_date",
            "valid_to",
            "rank",
            "avg_turnover_63d",
            "isin"
        ]
    ].copy()

    result = result.rename(
        columns={
            "rank": "universe_rank",
            "avg_turnover_63d": "universe_avg_turnover_63d",
            "isin": "universe_isin"
        }
    )

    if result.duplicated(
        ["symbol", "rebalance_date", "valid_to"]
    ).any():
        raise ValueError(
            "Duplicate source membership intervals detected."
        )

    return result


# ============================================================
# 4. VALIDATE HISTORICAL SECURITY IDENTITIES
# ============================================================

def validate_identities(panel):

    print(
        "\nSTEP 6: Validating historical security identities"
    )

    history = pd.read_parquet(
        RAW / "symbol_history" / "nse.parquet"
    )

    history["valid_from"] = pd.to_datetime(
        history["valid_from"]
    )

    history["valid_to"] = pd.to_datetime(
        history["valid_to"]
    )

    # Normalize ISIN values.
    for col in ["isin", "universe_isin"]:
        panel[col] = (
            panel[col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    history["isin"] = (
        history["isin"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # Check symbol-history interval overlaps.
    history = history.sort_values(
        ["symbol", "valid_from", "valid_to"]
    ).reset_index(drop=True)

    previous_end = (
        history.groupby("symbol")["valid_to"].shift(1)
    )

    history_overlaps = (
        previous_end.notna()
        & (history["valid_from"] <= previous_end)
    )

    if history_overlaps.any():
        raise ValueError(
            "Overlapping symbol-history intervals detected."
        )

    history_symbols = set(
        history["symbol"].dropna().unique()
    )

    # --------------------------------------------------------
    # A. DAILY PRICE IDENTITY
    # --------------------------------------------------------

    daily_history = history.rename(
        columns={
            "isin": "history_daily_isin",
            "valid_from": "history_daily_from",
            "valid_to": "history_daily_to"
        }
    )

    daily_check = panel[
        ["date", "symbol", "isin"]
    ].merge(
        daily_history[
            [
                "symbol",
                "history_daily_isin",
                "history_daily_from",
                "history_daily_to"
            ]
        ],
        on="symbol",
        how="left"
    )

    daily_check = daily_check[
        (daily_check["date"] >= daily_check["history_daily_from"])
        & (daily_check["date"] <= daily_check["history_daily_to"])
    ].copy()

    daily_check["daily_identity_valid"] = (
        daily_check["isin"].ne("")
        & daily_check["history_daily_isin"].ne("")
        & (
            daily_check["isin"]
            == daily_check["history_daily_isin"]
        )
    )

    daily_covered_keys = set(
        zip(
            daily_check["date"],
            daily_check["symbol"]
        )
    )

    daily_valid_keys = set(
        zip(
            daily_check.loc[
                daily_check["daily_identity_valid"], "date"
            ],
            daily_check.loc[
                daily_check["daily_identity_valid"], "symbol"
            ]
        )
    )

    # --------------------------------------------------------
    # B. UNIVERSE SNAPSHOT IDENTITY
    # --------------------------------------------------------

    snapshot_history = history.rename(
        columns={
            "isin": "history_snapshot_isin",
            "valid_from": "history_snapshot_from",
            "valid_to": "history_snapshot_to"
        }
    )

    snapshot_check = panel[
        [
            "date",
            "symbol",
            "rebalance_date",
            "universe_isin"
        ]
    ].merge(
        snapshot_history[
            [
                "symbol",
                "history_snapshot_isin",
                "history_snapshot_from",
                "history_snapshot_to"
            ]
        ],
        on="symbol",
        how="left"
    )

    snapshot_check = snapshot_check[
        (
            snapshot_check["rebalance_date"]
            >= snapshot_check["history_snapshot_from"]
        )
        & (
            snapshot_check["rebalance_date"]
            <= snapshot_check["history_snapshot_to"]
        )
    ].copy()

    snapshot_check["snapshot_identity_valid"] = (
        snapshot_check["universe_isin"].ne("")
        & snapshot_check["history_snapshot_isin"].ne("")
        & (
            snapshot_check["universe_isin"]
            == snapshot_check["history_snapshot_isin"]
        )
    )

    snapshot_covered_keys = set(
        zip(
            snapshot_check["date"],
            snapshot_check["symbol"]
        )
    )

    snapshot_valid_keys = set(
        zip(
            snapshot_check.loc[
                snapshot_check["snapshot_identity_valid"], "date"
            ],
            snapshot_check.loc[
                snapshot_check["snapshot_identity_valid"], "symbol"
            ]
        )
    )

    # --------------------------------------------------------
    # C. CREATE INDIVIDUAL VALIDATION FLAGS
    # --------------------------------------------------------

    panel["has_symbol_history"] = (
        panel["symbol"].isin(history_symbols)
    )

    panel["daily_history_covered"] = [
        (date, symbol) in daily_covered_keys
        for date, symbol in zip(
            panel["date"], panel["symbol"]
        )
    ]

    panel["snapshot_history_covered"] = [
        (date, symbol) in snapshot_covered_keys
        for date, symbol in zip(
            panel["date"], panel["symbol"]
        )
    ]

    panel["daily_identity_validated"] = [
        (date, symbol) in daily_valid_keys
        for date, symbol in zip(
            panel["date"], panel["symbol"]
        )
    ]

    panel["snapshot_identity_validated"] = [
        (date, symbol) in snapshot_valid_keys
        for date, symbol in zip(
            panel["date"], panel["symbol"]
        )
    ]

    # --------------------------------------------------------
    # D. CLASSIFY IDENTITY STATUS
    # --------------------------------------------------------

    no_history = ~panel["has_symbol_history"]

    missing_identifier = (
        panel["isin"].eq("")
        | panel["universe_isin"].eq("")
    )

    missing_interval = (
        ~panel["daily_history_covered"]
        | ~panel["snapshot_history_covered"]
    )

    # Only classify a conflict when:
    # - Both identifiers are present.
    # - Both historical intervals are available.
    # - At least one identifier disagrees with history.

    identity_conflict = (
        panel["daily_history_covered"]
        & panel["snapshot_history_covered"]
        & ~missing_identifier
        & (
            ~panel["daily_identity_validated"]
            | ~panel["snapshot_identity_validated"]
        )
    )

    panel["identity_status"] = "validated"

    # Apply mutually exclusive classification.
    panel.loc[
        identity_conflict,
        "identity_status"
    ] = "identity_conflict"

    panel.loc[
        missing_interval,
        "identity_status"
    ] = "history_interval_unavailable"

    panel.loc[
        missing_identifier,
        "identity_status"
    ] = "identifier_missing"

    panel.loc[
        no_history,
        "identity_status"
    ] = "history_unavailable"

    # Final Boolean must agree with classification.
    panel["identity_validated"] = (
        panel["identity_status"] == "validated"
    )

    # --------------------------------------------------------
    # E. PRINT CLASSIFICATION RESULTS
    # --------------------------------------------------------

    print("\nIDENTITY STATUS SUMMARY")

    print(
        panel["identity_status"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nINDIVIDUAL VALIDATION RESULTS")

    print(
        "Daily identity validated:",
        int(panel["daily_identity_validated"].sum())
    )

    print(
        "Snapshot identity validated:",
        int(panel["snapshot_identity_validated"].sum())
    )

    print(
        "Fully identity validated:",
        int(panel["identity_validated"].sum())
    )

    print(
        "Identity unvalidated:",
        int((~panel["identity_validated"]).sum())
    )

    return panel


# ============================================================
# 5. MAIN PIPELINE
# ============================================================

def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS.mkdir(
        parents=True,
        exist_ok=True
    )

    # STEP 1
    print("\nSTEP 1: Loading raw EQ prices")

    prices = load_prices()

    # STEP 2
    print("\nSTEP 2: Loading adjusted prices")

    adjusted = load_adjusted()

    keys = ["date", "symbol", "series"]

    if adjusted.duplicated(keys).any():
        raise ValueError(
            "Duplicate adjusted price keys detected."
        )

    # STEP 3
    print("\nSTEP 3: Joining adjusted prices")

    prices = prices.merge(
        adjusted,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    missing_adjusted_raw = int(
        prices["adj_close"].isna().sum()
    )

    print(
        "Missing adjusted close in raw EQ data:",
        missing_adjusted_raw
    )

    # STEP 4
    print(
        "\nSTEP 4: Loading exact historical universe intervals"
    )

    universe = load_universe()

    print(
        "Membership intervals:",
        len(universe)
    )

    # STEP 5
    print(
        "\nSTEP 5: Joining point-in-time membership"
    )

    panel = prices.merge(
        universe,
        on="symbol",
        how="inner",
        validate="many_to_many"
    )

    panel = panel[
        (panel["date"] >= panel["rebalance_date"])
        & (panel["date"] <= panel["valid_to"])
    ].copy()

    duplicate_keys = panel.duplicated(
        ["date", "symbol"],
        keep=False
    )

    duplicate_count = int(
        duplicate_keys.sum()
    )

    print(
        "Duplicate date/symbol rows after interval filtering:",
        duplicate_count
    )

    if duplicate_count:
        print(
            panel.loc[
                duplicate_keys,
                [
                    "date",
                    "symbol",
                    "rebalance_date",
                    "valid_to"
                ]
            ].head(20).to_string(index=False)
        )

        raise ValueError(
            "Multiple membership records matched the same "
            "daily stock observation."
        )

    # --------------------------------------------------------
    # IDENTIFIER DIFFERENCE FLAG
    # --------------------------------------------------------

    raw_isin = (
        panel["isin"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    universe_isin = (
        panel["universe_isin"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    panel["isin_mismatch"] = (
        raw_isin.ne("")
        & universe_isin.ne("")
        & raw_isin.ne(universe_isin)
    )

    print(
        "ISIN mismatches:",
        int(panel["isin_mismatch"].sum())
    )

    # STEP 6
    panel = validate_identities(panel)

    # --------------------------------------------------------
    # FINAL INTEGRITY CHECKS
    # --------------------------------------------------------

    panel = panel.sort_values(
        ["date", "symbol"]
    ).reset_index(drop=True)

    if panel.duplicated(["date", "symbol"]).any():
        raise ValueError(
            "Final panel contains duplicate daily keys."
        )

    if panel["adj_close"].isna().any():
        raise ValueError(
            "Final panel contains missing adjusted closing prices."
        )

    if panel["identity_status"].isna().any():
        raise ValueError(
            "Some observations have no identity status."
        )

    if panel["identity_status"].value_counts().sum() != len(panel):
        raise ValueError(
            "Identity classification does not cover every row."
        )

    # STEP 7
    output_path = (
        OUTPUT / "nse_eq_top500_2010_2025.parquet"
    )

    print("\nSTEP 7: Saving research panel")

    panel.to_parquet(
        output_path,
        index=False,
        compression="snappy"
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    identity_counts = (
        panel["identity_status"]
        .value_counts()
        .to_dict()
    )

    report = {
        "period": "2010-2025",
        "exchange": "NSE",
        "series": "EQ",

        "raw_eq_rows": len(prices),
        "panel_rows": len(panel),

        "unique_symbols": int(
            panel["symbol"].nunique()
        ),

        "unique_dates": int(
            panel["date"].nunique()
        ),

        "missing_adjusted_close_raw": (
            missing_adjusted_raw
        ),

        "missing_adjusted_close_panel": int(
            panel["adj_close"].isna().sum()
        ),

        "isin_mismatches": int(
            panel["isin_mismatch"].sum()
        ),

        "identity_validated_rows": int(
            panel["identity_validated"].sum()
        ),

        "identity_unvalidated_rows": int(
            (~panel["identity_validated"]).sum()
        ),

        "daily_identity_validated_rows": int(
            panel["daily_identity_validated"].sum()
        ),

        "snapshot_identity_validated_rows": int(
            panel["snapshot_identity_validated"].sum()
        ),

        "symbols_without_history": int(
            panel.loc[
                ~panel["has_symbol_history"],
                "symbol"
            ].nunique()
        ),

        "identity_status_counts": {
            str(status): int(count)
            for status, count in identity_counts.items()
        },

        "history_interval_unavailable_rows": int(
            (
                panel["identity_status"]
                == "history_interval_unavailable"
            ).sum()
        ),

        "identifier_missing_rows": int(
            (
                panel["identity_status"]
                == "identifier_missing"
            ).sum()
        ),

        "identity_conflict_rows": int(
            (
                panel["identity_status"]
                == "identity_conflict"
            ).sum()
        ),

        "history_unavailable_rows": int(
            (
                panel["identity_status"]
                == "history_unavailable"
            ).sum()
        ),

        "duplicate_date_symbol_keys": int(
            panel.duplicated(
                ["date", "symbol"]
            ).sum()
        ),

        "date_min": str(
            panel["date"].min()
        ),

        "date_max": str(
            panel["date"].max()
        ),

        "membership_snapshots": int(
            panel["rebalance_date"].nunique()
        ),

        "membership_intervals": len(universe),

        "output": str(output_path)
    }

    report_path = (
        REPORTS / "integrated_panel_report.json"
    )

    with report_path.open("w") as file:
        json.dump(
            report,
            file,
            indent=2
        )

    print("\n" + "=" * 60)
    print("FINAL INTEGRATED PANEL REPORT")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    print("\nPanel saved:", output_path)
    print("Report saved:", report_path)


if __name__ == "__main__":
    main()
