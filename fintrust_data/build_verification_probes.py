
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

LABEL_PATH = (
    ROOT / "data" / "processed"
    / "validation_material_failure_labels.parquet"
)

OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "day2"

OUTPUT_PATH = (
    OUTPUT_DIR / "validation_verification_probes.parquet"
)

REPORT_PATH = (
    REPORT_DIR / "verification_probe_report.json"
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
RF_SAMPLE_SIZE = 200_000

# Keep the same initial perturbation design so that
# this experiment isolates the calibration correction.
PERTURBATION_SIZE = 0.05

STABILITY_SAMPLE_SIZE = 30_000

# The first 80% of unique training target dates are
# used to fit the calibration model. The final 20%
# are used only to calibrate probe thresholds.
CALIBRATION_TRAIN_FRACTION = 0.80


def fit_model(train, model_name):
    if len(train) == 0:
        raise ValueError(f"{model_name} has no training rows.")

    sample_size = min(RF_SAMPLE_SIZE, len(train))

    sample = train.sample(
        n=sample_size,
        random_state=RANDOM_STATE,
    )

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=20,
        max_features=0.8,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    model.fit(
        sample[FEATURES].astype("float32"),
        sample[TARGET].astype("float64"),
    )

    print(
        f"{model_name} training sample:",
        f"{sample_size:,}",
    )

    return model, sample_size


def calculate_metrics(labels, signal):
    actual_failure = labels.astype(bool)
    flagged = signal.astype(bool)

    tp = int((actual_failure & flagged).sum())
    fp = int((~actual_failure & flagged).sum())
    fn = int((actual_failure & ~flagged).sum())
    tn = int((~actual_failure & ~flagged).sum())

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    false_positive_rate = (
        fp / (fp + tn) if fp + tn > 0 else 0.0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": false_positive_rate,
        "flagged_observations": int(flagged.sum()),
        "flag_rate": float(flagged.mean()),
    }


def apply_positive_perturbation(X, perturbation):
    X_perturbed = X.copy()

    for feature in FEATURES:
        X_perturbed[feature] = (
            X_perturbed[feature] + perturbation[feature]
        )

    return X_perturbed


def main():
    print("\nSTEP 1: Loading project datasets")

    for path in [
        FEATURE_PATH,
        PREDICTION_PATH,
        LABEL_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    df = pd.read_parquet(FEATURE_PATH)
    predictions = pd.read_parquet(PREDICTION_PATH)
    labels = pd.read_parquet(LABEL_PATH)

    required_feature_columns = (
        FEATURES
        + [
            TARGET,
            "date",
            "target_date",
            "symbol",
            "dataset_split",
        ]
    )

    for column in required_feature_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing feature dataset column: {column}"
            )

    prediction_columns = [
        "date",
        "target_date",
        "symbol",
        "random_forest_prediction",
    ]

    label_columns = [
        "date",
        "target_date",
        "symbol",
        "material_failure",
        "absolute_error",
    ]

    for column in prediction_columns:
        if column not in predictions.columns:
            raise ValueError(
                f"Missing prediction column: {column}"
            )

    for column in label_columns:
        if column not in labels.columns:
            raise ValueError(
                f"Missing label column: {column}"
            )

    for frame in [df, predictions, labels]:
        frame["date"] = pd.to_datetime(frame["date"])
        frame["target_date"] = pd.to_datetime(
            frame["target_date"]
        )

    train = df[
        df["dataset_split"] == "train"
    ].copy()

    validation = df[
        df["dataset_split"] == "validation"
    ].copy()

    if train.empty or validation.empty:
        raise ValueError(
            "Training or validation dataset is empty."
        )

    print("Training rows:", f"{len(train):,}")
    print("Validation rows:", f"{len(validation):,}")

    print("\nSTEP 2: Creating chronological calibration split")

    unique_target_dates = np.array(
        sorted(train["target_date"].dropna().unique())
    )

    split_index = int(
        len(unique_target_dates)
        * CALIBRATION_TRAIN_FRACTION
    )

    if split_index <= 0 or split_index >= len(unique_target_dates):
        raise ValueError(
            "Unable to create chronological calibration split."
        )

    calibration_fit_end = pd.Timestamp(
        unique_target_dates[split_index - 1]
    )

    fit_train = train[
        train["target_date"] <= calibration_fit_end
    ].copy()

    calibration = train[
        train["target_date"] > calibration_fit_end
    ].copy()

    if fit_train.empty or calibration.empty:
        raise ValueError(
            "Calibration training or calibration period is empty."
        )

    if (
        fit_train["target_date"].max()
        >= calibration["target_date"].min()
    ):
        raise ValueError(
            "Chronological calibration split is invalid."
        )

    print("Calibration model training rows:", f"{len(fit_train):,}")
    print("Out-of-sample calibration rows:", f"{len(calibration):,}")
    print("Calibration training ends:", calibration_fit_end.date())
    print(
        "Calibration evaluation begins:",
        calibration["target_date"].min().date(),
    )

    print("\nSTEP 3: Fitting calibration model")

    calibration_model, calibration_sample_size = fit_model(
        fit_train,
        "Calibration model",
    )

    print("\nSTEP 4: Calibrating prediction magnitude probe")

    # These predictions are out-of-sample:
    # the calibration model has not seen these dates.
    calibration_predictions = calibration_model.predict(
        calibration[FEATURES].astype("float32")
    )

    calibration_magnitudes = np.abs(
        calibration_predictions
    )

    magnitude_threshold = float(
        np.quantile(calibration_magnitudes, 0.90)
    )

    print(
        "Out-of-sample training 90th percentile "
        "prediction magnitude:",
        f"{magnitude_threshold:.8f}",
    )

    print("\nSTEP 5: Calibrating prediction stability probe")

    # Feature scales are calculated using only the
    # calibration model's fitting period.
    feature_scales = (
        fit_train[FEATURES]
        .std()
        .replace(0, 1)
        .fillna(1)
    )

    perturbation = (
        PERTURBATION_SIZE * feature_scales
    )

    stability_size = min(
        STABILITY_SAMPLE_SIZE,
        len(calibration),
    )

    stability_sample = calibration.sample(
        n=stability_size,
        random_state=RANDOM_STATE,
    )

    X_calibration = stability_sample[
        FEATURES
    ].astype("float32")

    X_calibration_perturbed = apply_positive_perturbation(
        X_calibration,
        perturbation,
    )

    original_calibration_predictions = (
        calibration_model.predict(X_calibration)
    )

    perturbed_calibration_predictions = (
        calibration_model.predict(X_calibration_perturbed)
    )

    calibration_prediction_changes = np.abs(
        perturbed_calibration_predictions
        - original_calibration_predictions
    )

    stability_threshold = float(
        np.quantile(
            calibration_prediction_changes,
            0.95,
        )
    )

    print(
        "Training-only stability calibration sample:",
        f"{stability_size:,}",
    )

    print(
        "Out-of-sample 95th percentile prediction change:",
        f"{stability_threshold:.8f}",
    )

    print("\nSTEP 6: Fitting final prediction model")

    # This reproduces the original full-training model
    # configuration used for the validation experiment.
    model, training_sample_size = fit_model(
        train,
        "Final prediction model",
    )

    print("\nSTEP 7: Joining validation predictions and labels")

    data = validation.merge(
        predictions[prediction_columns],
        on=["date", "target_date", "symbol"],
        how="inner",
        validate="one_to_one",
    )

    data = data.merge(
        labels[label_columns],
        on=["date", "target_date", "symbol"],
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(validation):
        raise ValueError(
            "Validation join did not preserve all rows. "
            f"Expected {len(validation):,}, got {len(data):,}."
        )

    if data["material_failure"].isna().any():
        raise ValueError(
            "Missing material failure labels in validation data."
        )

    print("Matched observations:", f"{len(data):,}")

    print("\nSTEP 8: Applying calibrated probes")

    # Volatility threshold is based only on training data.
    volatility_threshold = float(
        train["volatility_20d"].quantile(0.75)
    )

    data["volatility_probe"] = (
        data["volatility_20d"] > volatility_threshold
    ).astype("int8")

    # Magnitude threshold comes from out-of-sample
    # predictions on the training calibration period.
    data["prediction_magnitude_probe"] = (
        data["random_forest_prediction"].abs()
        > magnitude_threshold
    ).astype("int8")

    # Apply the same feature perturbation to validation.
    X_validation = data[
        FEATURES
    ].astype("float32")

    X_validation_perturbed = apply_positive_perturbation(
        X_validation,
        perturbation,
    )

    validation_original_predictions = model.predict(
        X_validation
    )

    validation_perturbed_predictions = model.predict(
        X_validation_perturbed
    )

    data["prediction_stability_change"] = np.abs(
        validation_perturbed_predictions
        - validation_original_predictions
    )

    data["prediction_stability_probe"] = (
        data["prediction_stability_change"]
        > stability_threshold
    ).astype("int8")

    print("\nSTEP 9: Combining probe flags")

    data["number_of_probes_triggered"] = (
        data["volatility_probe"]
        + data["prediction_magnitude_probe"]
        + data["prediction_stability_probe"]
    )

    data["any_probe_triggered"] = (
        data["number_of_probes_triggered"] > 0
    ).astype("int8")

    data["all_probes_triggered"] = (
        data["number_of_probes_triggered"] == 3
    ).astype("int8")

    print("\nSTEP 10: Evaluating probes")

    probe_results = {}

    probe_names = [
        "volatility_probe",
        "prediction_magnitude_probe",
        "prediction_stability_probe",
        "any_probe_triggered",
        "all_probes_triggered",
    ]

    for probe in probe_names:
        metrics = calculate_metrics(
            data["material_failure"],
            data[probe],
        )

        probe_results[probe] = metrics

        print(f"\n{probe}")
        print(
            "Flagged:",
            f"{metrics['flagged_observations']:,}",
        )
        print("Precision:", f"{metrics['precision']:.4f}")
        print("Recall:", f"{metrics['recall']:.4f}")
        print(
            "False positive rate:",
            f"{metrics['false_positive_rate']:.4f}",
        )

    print("\nSTEP 11: Saving probe outputs")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_columns = [
        "date",
        "target_date",
        "symbol",
        "random_forest_prediction",
        "material_failure",
        "absolute_error",
        "volatility_20d",
        "prediction_stability_change",
        "volatility_probe",
        "prediction_magnitude_probe",
        "prediction_stability_probe",
        "number_of_probes_triggered",
        "any_probe_triggered",
        "all_probes_triggered",
    ]

    data[output_columns].to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    report = {
        "project": "FinTrust",
        "experiment": (
            "Verification probes with chronological "
            "training-only threshold calibration"
        ),
        "evaluation_split": "validation",
        "test_set_used": False,

        "training_rows": int(len(train)),
        "calibration_fit_rows": int(len(fit_train)),
        "calibration_evaluation_rows": int(len(calibration)),
        "validation_rows": int(len(data)),

        "calibration_training_end_target_date": (
            calibration_fit_end.strftime("%Y-%m-%d")
        ),
        "calibration_evaluation_start_target_date": (
            calibration["target_date"].min().strftime("%Y-%m-%d")
        ),
        "calibration_evaluation_end_target_date": (
            calibration["target_date"].max().strftime("%Y-%m-%d")
        ),

        "calibration_model_sample_size": int(
            calibration_sample_size
        ),
        "final_model_sample_size": int(
            training_sample_size
        ),

        "volatility_threshold": volatility_threshold,
        "volatility_threshold_method": (
            "75th percentile of training-period volatility."
        ),

        "prediction_magnitude_threshold": magnitude_threshold,
        "prediction_magnitude_threshold_method": (
            "90th percentile of absolute predictions from a "
            "calibration model trained on the first 80% of "
            "training target dates and evaluated on the final "
            "20% of training target dates."
        ),

        "stability_perturbation_size": PERTURBATION_SIZE,
        "stability_calibration_sample_size": int(
            stability_size
        ),
        "stability_threshold": stability_threshold,
        "stability_method": (
            "95th percentile of absolute prediction changes "
            "on a reproducible sample from the final 20% of "
            "training target dates. The calibration model was "
            "trained only on the earlier 80%. Every feature "
            "was perturbed positively by 5% of its fitting-period "
            "standard deviation."
        ),

        "probe_results": probe_results,

        "methodological_warning": (
            "Thresholds were calibrated without using validation "
            "or test observations. The calibration model differs "
            "from the final model trained on the full training "
            "period, so threshold transfer should be examined. "
            "The stability probe uses one simultaneous positive "
            "perturbation direction and is not a complete "
            "robustness assessment. Probe metrics are validation "
            "diagnostics, not final test performance or proof "
            "of adaptive-controller effectiveness."
        ),

        "output_file": str(OUTPUT_PATH),
    }

    with open(REPORT_PATH, "w") as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\n" + "=" * 55)
    print("FINTRUST VERIFICATION PROBES COMPLETED")
    print("=" * 55)

    print("Probe dataset:", OUTPUT_PATH)
    print("Probe report:", REPORT_PATH)

    print(
        "\nThreshold calibration used training data only."
    )
    print("The test dataset has not been accessed.")


if __name__ == "__main__":
    main()
