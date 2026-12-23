"""Train a first, deliberately simple baseline on FinTrust's train split.

Validation is used for initial comparison. The test split is not loaded or scored.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, roc_auc_score, brier_score_loss, confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "model_ready"
OUT_DIR = ROOT / "reports" / "baseline"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "return_1d", "return_2d", "return_5d", "return_10d",
    "volatility_5d", "volatility_20d",
    "momentum_5d", "momentum_20d",
    "intraday_range", "close_location",
    "volume_change_1d", "volume_change_5d", "volume_ratio_20d",
]
TARGET = "target_up"

def score(name, y_true, y_pred, y_prob):
    result = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_up": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_up": float(recall_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "confusion_matrix_labels_0_1": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    try:
        result["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        result["roc_auc"] = None
    return result

def main():
    train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["Date"])
    val = pd.read_csv(DATA_DIR / "validation.csv", parse_dates=["Date"])

    X_train, y_train = train[FEATURES], train[TARGET].astype(int)
    X_val, y_val = val[FEATURES], val[TARGET].astype(int)

    # Simple majority-class benchmark based only on training labels.
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_val)
    dummy_prob = dummy.predict_proba(X_val)[:, 1]

    # Logistic regression is an interpretable, non-neural baseline.
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000, class_weight=None, random_state=42
        )),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    prob = model.predict_proba(X_val)[:, 1]

    results = {
        "validation_period": {
            "start": str(val["Date"].min().date()),
            "end": str(val["Date"].max().date()),
            "rows": int(len(val)),
        },
        "train_period": {
            "start": str(train["Date"].min().date()),
            "end": str(train["Date"].max().date()),
            "rows": int(len(train)),
        },
        "feature_columns": FEATURES,
        "validation_metrics": [
            score("training_majority_dummy", y_val, dummy_pred, dummy_prob),
            score("logistic_regression", y_val, pred, prob),
        ],
        "note": (
            "Validation only. Test split was not loaded or evaluated. "
            "This is a pilot baseline, not evidence of FinTrust verification effectiveness."
        ),
    }
    report = OUT_DIR / "validation_results.json"
    report.write_text(json.dumps(results, indent=2), encoding="utf-8")
    joblib.dump(model, OUT_DIR / "logistic_regression_pipeline.joblib")

    print("BASELINE TRAINING COMPLETE (VALIDATION ONLY)")
    print("Train rows:", len(train), "| Validation rows:", len(val))
    for item in results["validation_metrics"]:
        print("\\n", item["model"])
        for metric in ["accuracy", "balanced_accuracy", "precision_up",
                       "recall_up", "roc_auc", "brier_score"]:
            print(f"  {metric}: {item.get(metric)}")
        print("  confusion matrix [true 0/1, predicted 0/1]:",
              item["confusion_matrix_labels_0_1"])
    print("\\nReport:", report)
    print("Saved model:", OUT_DIR / "logistic_regression_pipeline.joblib")
    print("TEST SET WAS NOT USED.")

if __name__ == "__main__":
    main()
