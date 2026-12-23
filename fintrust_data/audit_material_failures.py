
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

LABEL_PATH = (
    ROOT / "data" / "processed"
    / "validation_material_failure_labels.parquet"
)

ERROR_CSV = (
    ROOT / "reports" / "day2"
    / "random_forest_error_analysis.csv"
)

REPORT_DIR = ROOT / "reports" / "day2"

REPORT_PATH = (
    REPORT_DIR / "material_failure_audit.json"
)

OUTPUT_CSV = (
    REPORT_DIR / "material_failure_group_analysis.csv"
)


def summarize_group(df, group_name):

    count = len(df)

    if count == 0:
        return {
            "group": str(group_name),
            "observations": 0,
        }

    failures = int(
        df["material_failure"].sum()
    )

    return {
        "group": str(group_name),
        "observations": int(count),
        "failures": failures,
        "failure_rate_pct": float(
            failures / count * 100
        ),
        "mean_absolute_error": float(
            df["absolute_error"].mean()
        ),
        "median_absolute_error": float(
            df["absolute_error"].median()
        ),
        "p95_absolute_error": float(
            df["absolute_error"].quantile(0.95)
        ),
    }


def main():

    print("\nSTEP 1: Loading validation labels")

    for path in [
        FEATURE_PATH,
        PREDICTION_PATH,
        LABEL_PATH,
        ERROR_CSV,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    labels = pd.read_parquet(LABEL_PATH)
    features = pd.read_parquet(FEATURE_PATH)

    features = features[
        features["dataset_split"] == "validation"
    ].copy()

    predictions = pd.read_parquet(PREDICTION_PATH)

    errors = pd.read_csv(ERROR_CSV)

    print("Label rows:", f"{len(labels):,}")

    labels["date"] = pd.to_datetime(labels["date"])
    labels["target_date"] = pd.to_datetime(
        labels["target_date"]
    )

    labels["year"] = labels["target_date"].dt.year

    print("\nSTEP 2: Verifying label consistency")

    threshold_values = (
        labels["failure_threshold"].unique()
    )

    if len(threshold_values) != 1:
        raise ValueError(
            "Expected exactly one failure threshold."
        )

    threshold = float(threshold_values[0])

    expected_failure = (
        labels["absolute_error"] > threshold
    ).astype("int8")

    if not np.array_equal(
        expected_failure.to_numpy(),
        labels["material_failure"].to_numpy()
    ):
        raise AssertionError(
            "Failure labels do not match the threshold."
        )

    print("Failure threshold:", threshold)
    print("Label consistency verified.")

    print("\nSTEP 3: Overall failure statistics")

    total = len(labels)

    failures = int(
        labels["material_failure"].sum()
    )

    overall = {
        "observations": int(total),
        "failures": failures,
        "non_failures": int(total - failures),
        "failure_rate_pct": float(
            failures / total * 100
        ),
        "mean_absolute_error": float(
            labels["absolute_error"].mean()
        ),
        "median_absolute_error": float(
            labels["absolute_error"].median()
        ),
        "p95_absolute_error": float(
            labels["absolute_error"].quantile(0.95)
        ),
        "p99_absolute_error": float(
            labels["absolute_error"].quantile(0.99)
        ),
    }

    print(json.dumps(overall, indent=4))

    print("\nSTEP 4: Failure rates by volatility")

    labels["volatility_regime"] = pd.qcut(
        labels["volatility_20d"],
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

    for group, subset in labels.groupby(
        "volatility_regime",
        observed=True
    ):

        result = summarize_group(
            subset,
            f"volatility_{group}"
        )

        volatility_results.append(result)

        print(
            f"{group}: "
            f"{result['failures']:,} failures / "
            f"{result['observations']:,} observations "
            f"({result['failure_rate_pct']:.3f}%)"
        )

    print("\nSTEP 5: Failure rates by prediction magnitude")

    labels["prediction_magnitude"] = (
        labels["random_forest_prediction"].abs()
    )

    labels["prediction_group"] = pd.qcut(
        labels["prediction_magnitude"],
        q=4,
        labels=[
            "small",
            "medium_low",
            "medium_high",
            "large",
        ],
        duplicates="drop"
    )

    magnitude_results = []

    for group, subset in labels.groupby(
        "prediction_group",
        observed=True
    ):

        result = summarize_group(
            subset,
            f"prediction_{group}"
        )

        magnitude_results.append(result)

        print(
            f"{group}: "
            f"{result['failures']:,} failures / "
            f"{result['observations']:,} observations "
            f"({result['failure_rate_pct']:.3f}%)"
        )

    print("\nSTEP 6: Annual failure rates")

    yearly_results = []

    for year, subset in labels.groupby("year"):

        result = summarize_group(
            subset,
            f"year_{year}"
        )

        yearly_results.append(result)

        print(
            f"{year}: "
            f"{result['failures']:,} / "
            f"{result['observations']:,} "
            f"({result['failure_rate_pct']:.3f}%)"
        )

    print("\nSTEP 7: Failure concentration by security")

    security_results = (
        labels.groupby("symbol")
        .agg(
            observations=("material_failure", "size"),
            failures=("material_failure", "sum"),
            mean_absolute_error=("absolute_error", "mean"),
        )
    )

    security_results["failure_rate_pct"] = (
        security_results["failures"]
        / security_results["observations"]
        * 100
    )

    security_results = (
        security_results
        .sort_values(
            ["failures", "failure_rate_pct"],
            ascending=False
        )
        .head(20)
        .reset_index()
    )

    print("\nTop 20 securities by failure count:")
    print(security_results.to_string(index=False))

    print("\nSTEP 8: Alternative threshold sensitivity")

    # This audit uses only the saved calibration threshold.
    # It does not refit models or alter the official labels.
    #
    # The actual alternative thresholds will be calculated
    # from the existing validation error distribution only
    # for descriptive sensitivity analysis. They must NOT
    # be used as the final research thresholds.

    threshold_sensitivity = []

    for quantile in [0.90, 0.95, 0.975, 0.99]:

        alternative_threshold = float(
            labels["absolute_error"].quantile(quantile)
        )

        alternative_failures = int(
            (
                labels["absolute_error"]
                > alternative_threshold
            ).sum()
        )

        threshold_sensitivity.append({
            "descriptive_validation_quantile": quantile,
            "descriptive_threshold": alternative_threshold,
            "failure_count": alternative_failures,
            "failure_rate_pct": (
                alternative_failures / total * 100
            ),
            "interpretation": (
                "Descriptive only; not eligible for "
                "controller tuning or final threshold selection."
            ),
        })

        print(
            f"Validation Q{quantile * 100:g}: "
            f"threshold={alternative_threshold:.6f}, "
            f"failures={alternative_failures:,}"
        )

    print("\nSTEP 9: Saving group analysis")

    group_rows = (
        [
            {**row, "analysis_type": "volatility"}
            for row in volatility_results
        ]
        + [
            {**row, "analysis_type": "prediction_magnitude"}
            for row in magnitude_results
        ]
        + [
            {**row, "analysis_type": "year"}
            for row in yearly_results
        ]
    )

    group_df = pd.DataFrame(group_rows)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    group_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("\nSTEP 10: Saving audit report")

    report = {
        "project": "FinTrust",
        "analysis": "Material failure label audit",
        "evaluation_split": "validation",
        "test_set_used": False,
        "official_failure_threshold": threshold,
        "overall": overall,
        "volatility_results": volatility_results,
        "prediction_magnitude_results": magnitude_results,
        "yearly_results": yearly_results,
        "top_20_securities_by_failure_count": (
            security_results.to_dict(orient="records")
        ),
        "descriptive_threshold_sensitivity": (
            threshold_sensitivity
        ),
        "group_analysis_csv": str(OUTPUT_CSV),
    }

    with open(REPORT_PATH, "w") as file:
        json.dump(
            report,
            file,
            indent=4,
            default=str
        )

    print("\n" + "=" * 55)
    print("MATERIAL FAILURE AUDIT COMPLETED")
    print("=" * 55)

    print("Group analysis:", OUTPUT_CSV)
    print("Audit report:", REPORT_PATH)

    print("\nThe test dataset has not been accessed.")


if __name__ == "__main__":
    main()
