
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed"
    / "fintrust_features_2012_2025.parquet"
)

OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "day2"

PREDICTION_PATH = (
    OUTPUT_DIR / "baseline_validation_predictions.parquet"
)

REPORT_PATH = (
    REPORT_DIR / "baseline_model_metrics.json"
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

# Random Forest uses a reproducible subset of training rows
# to keep computation manageable on a laptop.
RF_SAMPLE_SIZE = 200_000


def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    errors = y_true - y_pred

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    # Directional accuracy is evaluated using the sign
    # of predicted and realized returns.
    directional_accuracy = np.mean(
        np.sign(y_true) == np.sign(y_pred)
    )

    prediction_bias = np.mean(
        y_pred - y_true
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "directional_accuracy": float(
            directional_accuracy
        ),
        "prediction_bias": float(prediction_bias),
        "mean_actual_return": float(
            np.mean(y_true)
        ),
        "mean_predicted_return": float(
            np.mean(y_pred)
        ),
    }


def main():

    print("\nSTEP 1: Loading feature dataset")

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_parquet(DATA_PATH)

    print("Total observations:", f"{len(df):,}")

    train = df[
        df["dataset_split"] == "train"
    ].copy()

    validation = df[
        df["dataset_split"] == "validation"
    ].copy()

    # The test set is deliberately not loaded or evaluated.
    print("Training observations:", f"{len(train):,}")
    print("Validation observations:", f"{len(validation):,}")

    if train.empty or validation.empty:
        raise ValueError(
            "Training or validation data is empty."
        )

    print("\nSTEP 2: Preparing model inputs")

    X_train = train[FEATURES].astype("float32")
    y_train = train[TARGET].astype("float64")

    X_validation = (
        validation[FEATURES].astype("float32")
    )

    y_validation = (
        validation[TARGET].astype("float64")
    )

    if not np.isfinite(X_train.to_numpy()).all():
        raise ValueError(
            "Non-finite values found in training features."
        )

    if not np.isfinite(X_validation.to_numpy()).all():
        raise ValueError(
            "Non-finite values found in validation features."
        )

    if not np.isfinite(y_train.to_numpy()).all():
        raise ValueError(
            "Non-finite training targets found."
        )

    if not np.isfinite(y_validation.to_numpy()).all():
        raise ValueError(
            "Non-finite validation targets found."
        )

    results = {}
    prediction_frame = validation[
        ["date", "target_date", "symbol"]
    ].copy()

    y_true = y_validation.to_numpy()

    print("\nSTEP 3: Zero-return baseline")

    start = time.time()

    zero_predictions = np.zeros(
        len(validation),
        dtype=np.float64
    )

    results["zero_return"] = calculate_metrics(
        y_true,
        zero_predictions
    )

    results["zero_return"]["training_seconds"] = 0.0

    prediction_frame["zero_return_prediction"] = (
        zero_predictions
    )

    print("Zero-return baseline completed.")

    print("\nSTEP 4: Historical mean baseline")

    start = time.time()

    training_mean = float(y_train.mean())

    mean_predictions = np.full(
        len(validation),
        training_mean,
        dtype=np.float64
    )

    results["historical_mean"] = calculate_metrics(
        y_true,
        mean_predictions
    )

    results["historical_mean"]["training_seconds"] = (
        time.time() - start
    )

    results["historical_mean"]["training_mean"] = (
        training_mean
    )

    prediction_frame["historical_mean_prediction"] = (
        mean_predictions
    )

    print("Training-period mean:", training_mean)

    print("\nSTEP 5: Linear Regression")

    linear_model = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])

    start = time.time()

    linear_model.fit(
        X_train,
        y_train
    )

    linear_training_seconds = time.time() - start

    linear_predictions = linear_model.predict(
        X_validation
    )

    results["linear_regression"] = calculate_metrics(
        y_true,
        linear_predictions
    )

    results["linear_regression"]["training_seconds"] = (
        linear_training_seconds
    )

    prediction_frame["linear_regression_prediction"] = (
        linear_predictions
    )

    print("Linear Regression completed.")

    print("\nSTEP 6: Random Forest")

    sample_size = min(
        RF_SAMPLE_SIZE,
        len(train)
    )

    rf_train = train.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    X_rf = rf_train[FEATURES].astype("float32")
    y_rf = rf_train[TARGET].astype("float64")

    print(
        "Random Forest training sample:",
        f"{len(rf_train):,}"
    )

    random_forest = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=20,
        max_features=0.8,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    start = time.time()

    random_forest.fit(
        X_rf,
        y_rf
    )

    rf_training_seconds = time.time() - start

    rf_predictions = random_forest.predict(
        X_validation
    )

    results["random_forest"] = calculate_metrics(
        y_true,
        rf_predictions
    )

    results["random_forest"]["training_seconds"] = (
        rf_training_seconds
    )

    results["random_forest"]["training_sample_size"] = (
        int(sample_size)
    )

    prediction_frame["random_forest_prediction"] = (
        rf_predictions
    )

    print("Random Forest completed.")

    print("\nSTEP 7: Comparing validation metrics")

    comparison = pd.DataFrame(results).T

    print(
        comparison[
            [
                "mae",
                "rmse",
                "directional_accuracy",
                "prediction_bias",
                "training_seconds",
            ]
        ].to_string()
    )

    print("\nSTEP 8: Saving validation predictions")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_frame.to_parquet(
        PREDICTION_PATH,
        index=False
    )

    report = {
        "project": "FinTrust",
        "experiment": "Initial prediction baselines",
        "evaluation_split": "validation",
        "test_set_used": False,
        "feature_columns": FEATURES,
        "target": TARGET,
        "training_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "random_forest_training_rows": int(sample_size),
        "random_forest_parameters": {
            "n_estimators": 100,
            "max_depth": 12,
            "min_samples_leaf": 20,
            "max_features": 0.8,
            "random_state": RANDOM_STATE,
        },
        "metrics": results,
        "prediction_file": str(PREDICTION_PATH),
    }

    with open(REPORT_PATH, "w") as file:
        json.dump(
            report,
            file,
            indent=4
        )

    print("\n" + "=" * 55)
    print("FINTRUST BASELINE EXPERIMENT COMPLETED")
    print("=" * 55)

    print("Prediction file:", PREDICTION_PATH)
    print("Metrics report:", REPORT_PATH)

    print("\nThe test set has not been evaluated.")


if __name__ == "__main__":
    main()
