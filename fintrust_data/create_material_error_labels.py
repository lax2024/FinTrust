
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor


ROOT = Path(__file__).resolve().parents[1]

FEATURE_PATH = (
    ROOT / "data" / "processed"
    / "fintrust_features_2012_2025.parquet"
)

PREDICTION_PATH = (
    ROOT / "data" / "processed"
    / "baseline_validation_predictions.parquet"
)

OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "day2"

LABEL_PATH = (
    OUTPUT_DIR / "validation_material_failure_labels.parquet"
)

REPORT_PATH = (
    REPORT_DIR / "material_failure_label_report.json"
)

FEATURES = [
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

TARGET = "target_next_day_return"

RANDOM_STATE = 42
CALIBRATION_QUANTILE = 0.95
RF_SAMPLE_SIZE = 200_000


def main():

    print("\nSTEP 1: Loading training and validation data")

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(FEATURE_PATH)

    if not PREDICTION_PATH.exists():
        raise FileNotFoundError(PREDICTION_PATH)

    df = pd.read_parquet(FEATURE_PATH)

    predictions = pd.read_parquet(PREDICTION_PATH)

    df["date"] = pd.to_datetime(df["date"])
    df["target_date"] = pd.to_datetime(df["target_date"])

    predictions["date"] = pd.to_datetime(
        predictions["date"]
    )

    predictions["target_date"] = pd.to_datetime(
        predictions["target_date"]
    )

    train = df[
        df["dataset_split"] == "train"
    ].copy()

    validation = df[
        df["dataset_split"] == "validation"
    ].copy()

    print("Training rows:", f"{len(train):,}")
    print("Validation rows:", f"{len(validation):,}")
    print("Validation predictions:", f"{len(predictions):,}")

    if len(validation) != len(predictions):
        raise ValueError(
            "Validation prediction count does not match feature data."
        )

    print("\nSTEP 2: Creating chronological calibration split")

    train_dates = np.array(
        sorted(train["date"].unique())
    )

    calibration_start_index = int(
        len(train_dates) * 0.80
    )

    calibration_start_date = pd.Timestamp(
        train_dates[calibration_start_index]
    )

    # Training labels must have been realized before
    # the calibration prediction date.
    model_train = train[
        (train["date"] < calibration_start_date)
        & (train["target_date"] < calibration_start_date)
    ].copy()

    calibration = train[
        (train["date"] >= calibration_start_date)
        & (train["target_date"] <= train["date"].max())
    ].copy()

    print(
        "Calibration start:",
        calibration_start_date
    )

    print(
        "Calibration model training rows:",
        f"{len(model_train):,}"
    )

    print(
        "Calibration evaluation rows:",
        f"{len(calibration):,}"
    )

    if model_train.empty or calibration.empty:
        raise ValueError(
            "Calibration split is empty."
        )

    if model_train["target_date"].max() >= calibration["date"].min():
        raise AssertionError(
            "Calibration training labels overlap calibration dates."
        )

    print("\nSTEP 3: Training calibration Random Forest")

    sample_size = min(
        RF_SAMPLE_SIZE,
        len(model_train)
    )

    model_sample = model_train.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    calibration_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=20,
        max_features=0.8,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    calibration_model.fit(
        model_sample[FEATURES].astype("float32"),
        model_sample[TARGET].astype("float64")
    )

    print("Calibration model trained.")
    print("Training sample:", f"{sample_size:,}")

    print("\nSTEP 4: Generating out-of-sample calibration predictions")

    calibration_predictions = calibration_model.predict(
        calibration[FEATURES].astype("float32")
    )

    calibration_actual = (
        calibration[TARGET].to_numpy()
    )

    calibration_errors = np.abs(
        calibration_actual - calibration_predictions
    )

    threshold = float(
        np.quantile(
            calibration_errors,
            CALIBRATION_QUANTILE
        )
    )

    print(
        "Calibration observations:",
        f"{len(calibration):,}"
    )

    print(
        "95th percentile absolute error threshold:",
        f"{threshold:.8f}"
    )

    print(
        "Calibration errors above threshold:",
        f"{np.mean(calibration_errors > threshold) * 100:.3f}%"
    )

    print("\nSTEP 5: Joining validation predictions")

    validation_labels = validation[
        [
            "date",
            "target_date",
            "symbol",
            TARGET,
            "volatility_20d",
            "volatility_5d",
        ]
    ].merge(
        predictions[
            [
                "date",
                "target_date",
                "symbol",
                "random_forest_prediction",
            ]
        ],
        on=["date", "target_date", "symbol"],
        how="inner",
        validate="one_to_one"
    )

    if len(validation_labels) != len(validation):
        raise ValueError(
            "Validation join did not preserve all observations."
        )

    print(
        "Matched validation observations:",
        f"{len(validation_labels):,}"
    )

    print("\nSTEP 6: Creating independent outcome-based labels")

    validation_labels["prediction_error"] = (
        validation_labels[TARGET]
        - validation_labels["random_forest_prediction"]
    )

    validation_labels["absolute_error"] = (
        validation_labels["prediction_error"].abs()
    )

    validation_labels["material_failure"] = (
        validation_labels["absolute_error"] > threshold
    ).astype("int8")

    validation_labels["failure_threshold"] = threshold

    validation_labels["failure_definition"] = (
        "absolute_prediction_error_above_training_calibration_p95"
    )

    failure_count = int(
        validation_labels["material_failure"].sum()
    )

    total_count = len(validation_labels)

    failure_rate = (
        failure_count / total_count
    )

    print(
        "Material failures:",
        f"{failure_count:,}"
    )

    print(
        "Non-failures:",
        f"{total_count - failure_count:,}"
    )

    print(
        "Validation failure rate:",
        f"{failure_rate * 100:.3f}%"
    )

    print("\nSTEP 7: Checking label consistency")

    expected_labels = (
        validation_labels["absolute_error"] > threshold
    ).astype("int8")

    if not np.array_equal(
        expected_labels.to_numpy(),
        validation_labels["material_failure"].to_numpy()
    ):
        raise AssertionError(
            "Material failure labels are inconsistent."
        )

    if validation_labels["material_failure"].isna().any():
        raise AssertionError(
            "Missing material failure labels found."
        )

    print("Label consistency check passed.")

    print("\nSTEP 8: Saving validation labels")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_columns = [
        "date",
        "target_date",
        "symbol",
        TARGET,
        "random_forest_prediction",
        "prediction_error",
        "absolute_error",
        "volatility_20d",
        "volatility_5d",
        "failure_threshold",
        "material_failure",
        "failure_definition",
    ]

    validation_labels[output_columns].to_parquet(
        LABEL_PATH,
        index=False
    )

    print("\nSTEP 9: Saving methodology report")

    report = {
        "project": "FinTrust",
        "experiment": "Material prediction failure labeling",
        "evaluation_split": "validation",
        "test_set_used": False,
        "failure_definition": (
            "Absolute prediction error greater than "
            "the 95th percentile of out-of-sample "
            "training calibration errors."
        ),
        "calibration_quantile": CALIBRATION_QUANTILE,
        "failure_threshold": threshold,
        "calibration_start_date": str(
            calibration_start_date.date()
        ),
        "calibration_training_rows": int(
            len(model_train)
        ),
        "calibration_training_sample_size": int(
            sample_size
        ),
        "calibration_evaluation_rows": int(
            len(calibration)
        ),
        "calibration_error_rate_above_threshold": float(
            np.mean(calibration_errors > threshold)
        ),
        "validation_rows": int(total_count),
        "material_failures": failure_count,
        "non_failures": int(total_count - failure_count),
        "validation_failure_rate": float(failure_rate),
        "label_source": (
            "Realized next-session return compared with "
            "Random Forest prediction."
        ),
        "label_independent_of_verification_probes": True,
        "label_file": str(LABEL_PATH),
    }

    with open(REPORT_PATH, "w") as file:
        json.dump(
            report,
            file,
            indent=4
        )

    print("\n" + "=" * 55)
    print("FINTRUST MATERIAL FAILURE LABELING COMPLETED")
    print("=" * 55)

    print("Failure threshold:", threshold)
    print("Validation observations:", f"{total_count:,}")
    print("Material failures:", f"{failure_count:,}")
    print("Failure rate:", f"{failure_rate * 100:.3f}%")

    print("Labels:", LABEL_PATH)
    print("Report:", REPORT_PATH)

    print("\nThe test dataset has not been accessed.")


if __name__ == "__main__":
    main()
