
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FEATURE_PATH = (
    ROOT / "data" / "processed"
    / "fintrust_features_2012_2025.parquet"
)

PREDICTION_PATH = (
    ROOT / "data" / "processed"
    / "baseline_validation_predictions.parquet"
)

REPORT_DIR = ROOT / "reports" / "day2"

REPORT_PATH = (
    REPORT_DIR / "baseline_error_analysis.json"
)

TABLE_DIR = ROOT / "reports" / "day2"

ERROR_OUTPUT = (
    TABLE_DIR / "random_forest_error_analysis.csv"
)


def summarize_errors(df, group_name):

    actual = df["actual_return"]
    predicted = df["random_forest_prediction"]

    errors = actual - predicted
    absolute_errors = errors.abs()

    return {
        "group": str(group_name),
        "observations": int(len(df)),
        "mae": float(absolute_errors.mean()),
        "rmse": float(np.sqrt((errors ** 2).mean())),
        "mean_error": float(errors.mean()),
        "median_absolute_error": float(
            absolute_errors.median()
        ),
        "p90_absolute_error": float(
            absolute_errors.quantile(0.90)
        ),
        "p95_absolute_error": float(
            absolute_errors.quantile(0.95)
        ),
        "p99_absolute_error": float(
            absolute_errors.quantile(0.99)
        ),
    }


def main():

    print("\nSTEP 1: Loading validation predictions")

    if not PREDICTION_PATH.exists():
        raise FileNotFoundError(PREDICTION_PATH)

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(FEATURE_PATH)

    predictions = pd.read_parquet(
        PREDICTION_PATH
    )

    features = pd.read_parquet(
        FEATURE_PATH
    )

    features = features[
        features["dataset_split"] == "validation"
    ].copy()

    print(
        "Prediction rows:",
        f"{len(predictions):,}"
    )

    print(
        "Validation feature rows:",
        f"{len(features):,}"
    )

    print("\nSTEP 2: Joining predictions with actual returns")

    merge_columns = [
        "date",
        "target_date",
        "symbol",
        "target_next_day_return",
        "volatility_20d",
        "volatility_5d",
    ]

    analysis = predictions.merge(
        features[merge_columns],
        on=["date", "target_date", "symbol"],
        how="inner",
        validate="one_to_one"
    )

    analysis = analysis.rename(
        columns={
            "target_next_day_return": "actual_return"
        }
    )

    if len(analysis) != len(predictions):
        raise ValueError(
            "Prediction-feature join did not preserve all rows."
        )

    analysis = analysis.replace(
        [np.inf, -np.inf],
        np.nan
    )

    analysis = analysis.dropna(
        subset=[
            "actual_return",
            "random_forest_prediction",
            "volatility_20d",
        ]
    ).copy()

    print(
        "Matched observations:",
        f"{len(analysis):,}"
    )

    print("\nSTEP 3: Calculating prediction errors")

    analysis["error"] = (
        analysis["actual_return"]
        - analysis["random_forest_prediction"]
    )

    analysis["absolute_error"] = (
        analysis["error"].abs()
    )

    analysis["squared_error"] = (
        analysis["error"] ** 2
    )

    analysis["actual_direction"] = np.sign(
        analysis["actual_return"]
    )

    analysis["predicted_direction"] = np.sign(
        analysis["random_forest_prediction"]
    )

    analysis["direction_correct"] = (
        analysis["actual_direction"]
        == analysis["predicted_direction"]
    )

    print("\nSTEP 4: Overall error distribution")

    overall = summarize_errors(
        analysis,
        "all_validation_observations"
    )

    print(json.dumps(overall, indent=4))

    print("\nSTEP 5: Error by volatility regime")

    # Define regimes using validation-period volatility
    # quantiles. These are descriptive groups, not
    # thresholds for the eventual verification controller.
    analysis["volatility_regime"] = pd.qcut(
        analysis["volatility_20d"],
        q=4,
        labels=[
            "low",
            "medium_low",
            "medium_high",
            "high",
        ],
        duplicates="drop"
    )

    volatility_results = []

    for regime, subset in analysis.groupby(
        "volatility_regime",
        observed=True
    ):

        result = summarize_errors(
            subset,
            f"volatility_{regime}"
        )

        volatility_results.append(result)

        print(
            f"\n{regime}: "
            f"{len(subset):,} observations"
        )

        print(
            f"MAE: {result['mae']:.6f} | "
            f"RMSE: {result['rmse']:.6f} | "
            f"P95 error: {result['p95_absolute_error']:.6f}"
        )

    print("\nSTEP 6: Error by predicted-return magnitude")

    analysis["prediction_magnitude"] = (
        analysis["random_forest_prediction"].abs()
    )

    analysis["prediction_group"] = pd.qcut(
        analysis["prediction_magnitude"],
        q=4,
        labels=[
            "small",
            "medium_low",
            "medium_high",
            "large",
        ],
        duplicates="drop"
    )

    prediction_results = []

    for group, subset in analysis.groupby(
        "prediction_group",
        observed=True
    ):

        result = summarize_errors(
            subset,
            f"prediction_{group}"
        )

        result["directional_accuracy"] = float(
            subset["direction_correct"].mean()
        )

        prediction_results.append(result)

        print(
            f"\n{group}: "
            f"{len(subset):,} observations"
        )

        print(
            f"MAE: {result['mae']:.6f} | "
            f"RMSE: {result['rmse']:.6f} | "
            f"Direction: "
            f"{result['directional_accuracy']:.4f}"
        )

    print("\nSTEP 7: Error by year")

    analysis["year"] = (
        pd.to_datetime(analysis["target_date"]).dt.year
    )

    yearly_results = []

    for year, subset in analysis.groupby("year"):

        result = summarize_errors(
            subset,
            f"year_{year}"
        )

        yearly_results.append(result)

        print(
            f"{year}: "
            f"MAE={result['mae']:.6f}, "
            f"RMSE={result['rmse']:.6f}, "
            f"rows={len(subset):,}"
        )

    print("\nSTEP 8: Saving row-level error data")

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    analysis.to_csv(
        ERROR_OUTPUT,
        index=False
    )

    print("\nSTEP 9: Saving analysis report")

    report = {
        "project": "FinTrust",
        "analysis": "Random Forest validation error analysis",
        "evaluation_split": "validation",
        "test_set_used": False,
        "observations": int(len(analysis)),
        "overall": overall,
        "volatility_regimes": volatility_results,
        "prediction_magnitude_groups": prediction_results,
        "yearly_results": yearly_results,
        "row_level_error_file": str(ERROR_OUTPUT),
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(REPORT_PATH, "w") as file:
        json.dump(
            report,
            file,
            indent=4
        )

    print("\n" + "=" * 55)
    print("FINTRUST ERROR ANALYSIS COMPLETED")
    print("=" * 55)

    print("Error data:", ERROR_OUTPUT)
    print("Analysis report:", REPORT_PATH)

    print(
        "\nThe test dataset has not been accessed."
    )


if __name__ == "__main__":
    main()
