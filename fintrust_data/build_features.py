
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

PANEL_PATH = (
    ROOT / "data" / "processed"
    / "nse_eq_top500_2010_2025.parquet"
)

OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "day2"

OUTPUT_PATH = (
    OUTPUT_DIR / "fintrust_features_2012_2025.parquet"
)

REPORT_PATH = (
    REPORT_DIR / "feature_engineering_report.json"
)


def main():

    print("\nSTEP 1: Loading integrated panel")

    if not PANEL_PATH.exists():
        raise FileNotFoundError(PANEL_PATH)

    df = pd.read_parquet(PANEL_PATH)

    df["date"] = pd.to_datetime(df["date"])

    print("Original rows:", f"{len(df):,}")

    print("\nSTEP 2: Selecting primary research period")

    df = df[
        (df["date"] >= "2012-01-01")
        & (df["date"] <= "2025-12-31")
        & (df["identity_status"] == "validated")
    ].copy()

    df = df.sort_values(
        ["symbol", "date"]
    ).reset_index(drop=True)

    print("Primary sample rows:", f"{len(df):,}")
    print("Unique symbols:", df["symbol"].nunique())
    print("Unique dates:", df["date"].nunique())

    if df.empty:
        raise ValueError("Primary sample is empty.")

    print("\nSTEP 3: Creating market trading calendar")

    calendar = pd.DatetimeIndex(
        sorted(df["date"].unique())
    )

    date_to_index = {
        date: index
        for index, date in enumerate(calendar)
    }

    df["calendar_index"] = (
        df["date"].map(date_to_index)
    )

    grouped = df.groupby("symbol", sort=False)

    # Previous observation for each security.
    previous_close = (
        grouped["adj_close"].shift(1)
    )

    previous_index = (
        grouped["calendar_index"].shift(1)
    )

    previous_is_consecutive = (
        df["calendar_index"] - previous_index == 1
    )

    df["daily_return"] = (
        df["adj_close"] / previous_close - 1
    )

    df.loc[
        ~previous_is_consecutive,
        "daily_return"
    ] = np.nan

    print("\nSTEP 4: Creating return features")

    for period in [5, 20]:

        lagged_close = (
            df.groupby("symbol", sort=False)["adj_close"]
            .shift(period)
        )

        lagged_index = (
            df.groupby("symbol", sort=False)["calendar_index"]
            .shift(period)
        )

        valid_lag = (
            df["calendar_index"] - lagged_index == period
        )

        feature_name = f"return_{period}d"

        df[feature_name] = (
            df["adj_close"] / lagged_close - 1
        )

        df.loc[
            ~valid_lag,
            feature_name
        ] = np.nan

    df["return_1d"] = df["daily_return"]

    print("\nSTEP 5: Creating strictly consecutive volatility")

    for window in [5, 20]:

        def calculate_volatility(series):

            # Require every observation in the rolling
            # window to have a valid consecutive-session
            # daily return.
            return series.rolling(
                window=window,
                min_periods=window
            ).std()

        df[f"volatility_{window}d"] = (
            df.groupby("symbol", sort=False)["daily_return"]
            .transform(calculate_volatility)
        )

    print("\nSTEP 6: Creating price and market features")

    df["intraday_return"] = (
        df["close"] / df["open"] - 1
    )

    df["daily_range_pct"] = (
        (df["high"] - df["low"]) / df["prev_close"]
    )

    df["log_volume"] = np.log1p(
        df["volume"].clip(lower=0)
    )

    df["log_turnover"] = np.log1p(
        df["turnover"].clip(lower=0)
    )

    df["log_universe_turnover_63d"] = np.log1p(
        df["universe_avg_turnover_63d"].clip(lower=0)
    )

    df["universe_rank_feature"] = (
        df["universe_rank"]
    )

    print("\nSTEP 7: Creating next-session target")

    grouped = df.groupby("symbol", sort=False)

    next_close = (
        grouped["adj_close"].shift(-1)
    )

    next_date = (
        grouped["date"].shift(-1)
    )

    next_market_date = pd.Series(
        calendar[1:],
        index=calendar[:-1]
    )

    expected_next_date = df["date"].map(
        next_market_date
    )

    valid_next_session = (
        next_date == expected_next_date
    )

    df["target_next_day_return"] = (
        next_close / df["adj_close"] - 1
    )

    df["target_date"] = next_date

    df.loc[
        ~valid_next_session,
        "target_next_day_return"
    ] = np.nan

    df.loc[
        ~valid_next_session,
        "target_date"
    ] = pd.NaT

    print(
        "Valid next-session targets:",
        f"{df['target_next_day_return'].notna().sum():,}"
    )

    print("\nSTEP 8: Selecting model features")

    feature_columns = [
        "return_1d",
        "return_5d",
        "return_20d",
        "volatility_5d",
        "volatility_20d",
        "intraday_return",
        "daily_range_pct",
        "log_volume",
        "log_turnover",
        "log_universe_turnover_63d",
        "universe_rank_feature",
    ]

    target_column = "target_next_day_return"

    required_columns = (
        feature_columns + [target_column, "target_date"]
    )

    before_drop = len(df)

    model_df = df.dropna(
        subset=required_columns
    ).copy()

    model_df = model_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    model_df = model_df.dropna(
        subset=required_columns
    )

    print("Rows before filtering:", f"{before_drop:,}")
    print("Rows after filtering:", f"{len(model_df):,}")
    print(
        "Rows removed:",
        f"{before_drop - len(model_df):,}"
    )

    if model_df.empty:
        raise ValueError("No usable observations.")

    print("\nSTEP 9: Creating purged chronological splits")

    unique_dates = sorted(
        model_df["date"].unique()
    )

    number_of_dates = len(unique_dates)

    train_index = int(number_of_dates * 0.70)
    validation_index = int(number_of_dates * 0.85)

    train_cutoff = unique_dates[train_index - 1]

    validation_cutoff = (
        unique_dates[validation_index - 1]
    )

    # Assign based on the date on which the target
    # is actually observed, not just feature date.
    model_df["dataset_split"] = np.select(
        [
            model_df["target_date"] <= train_cutoff,
            model_df["target_date"] <= validation_cutoff,
        ],
        [
            "train",
            "validation",
        ],
        default="test",
    )

    split_summary = {}

    for split in ["train", "validation", "test"]:

        subset = model_df[
            model_df["dataset_split"] == split
        ]

        split_summary[split] = {
            "rows": int(len(subset)),
            "unique_feature_dates": int(
                subset["date"].nunique()
            ),
            "feature_date_min": str(
                subset["date"].min()
            ),
            "feature_date_max": str(
                subset["date"].max()
            ),
            "target_date_min": str(
                subset["target_date"].min()
            ),
            "target_date_max": str(
                subset["target_date"].max()
            ),
        }

        print(
            f"\n{split.upper()}"
        )

        print("Rows:", f"{len(subset):,}")
        print(
            "Feature dates:",
            subset["date"].min(),
            "to",
            subset["date"].max()
        )

        print(
            "Target dates:",
            subset["target_date"].min(),
            "to",
            subset["target_date"].max()
        )

    # Verify that no target realization crosses
    # the split's permitted boundary.
    train = model_df[
        model_df["dataset_split"] == "train"
    ]

    validation = model_df[
        model_df["dataset_split"] == "validation"
    ]

    test = model_df[
        model_df["dataset_split"] == "test"
    ]

    assert train["target_date"].max() <= train_cutoff

    assert validation["target_date"].min() > train_cutoff

    assert validation["target_date"].max() <= validation_cutoff

    assert test["target_date"].min() > validation_cutoff

    assert (
        train["target_date"].max()
        < validation["target_date"].min()
    )

    assert (
        validation["target_date"].max()
        < test["target_date"].min()
    )

    print("\nChronological target-date checks passed.")

    print("\nSTEP 10: Saving feature dataset")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_columns = [
        "date",
        "target_date",
        "symbol",
        "identity_status",
    ] + feature_columns + [
        target_column,
        "dataset_split",
    ]

    model_df[output_columns].to_parquet(
        OUTPUT_PATH,
        index=False
    )

    report = {
        "project": "FinTrust",
        "experiment": "Next-session return prediction",
        "source_panel": str(PANEL_PATH),
        "output_dataset": str(OUTPUT_PATH),
        "primary_period": "2012-2025",
        "target": target_column,
        "target_realization_date": "target_date",
        "feature_columns": feature_columns,
        "excluded_column": {
            "trades": "Excluded due to missing values."
        },
        "rows_before_filtering": int(before_drop),
        "rows_after_filtering": int(len(model_df)),
        "unique_symbols": int(
            model_df["symbol"].nunique()
        ),
        "unique_feature_dates": int(
            model_df["date"].nunique()
        ),
        "split_summary": split_summary,
        "target_date_leakage_checks_passed": True,
        "missing_values_in_model_columns": {
            col: int(model_df[col].isna().sum())
            for col in required_columns
        },
    }

    with open(REPORT_PATH, "w") as file:
        json.dump(
            report,
            file,
            indent=4,
            default=str
        )

    print("\n" + "=" * 55)
    print("FINTRUST FEATURE ENGINEERING COMPLETED")
    print("=" * 55)

    print("Final observations:", f"{len(model_df):,}")
    print("Features:", len(feature_columns))
    print("Dataset:", OUTPUT_PATH)
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
