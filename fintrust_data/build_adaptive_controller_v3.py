
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "data" / "processed"
    / "validation_verification_probes.parquet"
)

PROBE_REPORT_PATH = (
    ROOT / "reports" / "day2"
    / "verification_probe_report.json"
)

OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "day2"

OUTPUT_PATH = (
    OUTPUT_DIR / "validation_adaptive_controller_v3.parquet"
)

REPORT_PATH = (
    REPORT_DIR / "adaptive_controller_v3_report.json"
)

# Predefined policy parameters.
# These are not optimized using validation failure labels.
VOLATILITY_WEIGHT = 0.50
MAGNITUDE_WEIGHT = 0.50

LOW_RISK_THRESHOLD = 0.75
HIGH_RISK_THRESHOLD = 1.25

# Equal unit cost per executed probe.
PROBE_COST = 1


def calculate_metrics(labels, decisions):
    actual = labels.astype(bool)
    predicted = decisions.astype(bool)

    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())

    precision = (
        tp / (tp + fp) if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn) if tp + fn else 0.0
    )

    false_positive_rate = (
        fp / (fp + tn) if fp + tn else 0.0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": false_positive_rate,
        "flagged_observations": int(predicted.sum()),
    }


def main():

    print("\nSTEP 1: Loading validation probe data")

    for path in [INPUT_PATH, PROBE_REPORT_PATH]:
        if not path.exists():
            raise FileNotFoundError(path)

    data = pd.read_parquet(INPUT_PATH)

    with open(PROBE_REPORT_PATH, "r") as file:
        calibration_report = json.load(file)

    required_columns = [
        "date",
        "target_date",
        "symbol",
        "material_failure",
        "random_forest_prediction",
        "volatility_20d",
        "prediction_stability_change",
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    if data.empty:
        raise ValueError("Validation dataset is empty.")

    if data["material_failure"].isna().any():
        raise ValueError("Missing material failure labels.")

    print("Validation observations:", f"{len(data):,}")

    print("\nSTEP 2: Loading training-only thresholds")

    volatility_threshold = float(
        calibration_report["volatility_threshold"]
    )

    magnitude_threshold = float(
        calibration_report["prediction_magnitude_threshold"]
    )

    stability_threshold = float(
        calibration_report["stability_threshold"]
    )

    thresholds = {
        "volatility": volatility_threshold,
        "magnitude": magnitude_threshold,
        "stability": stability_threshold,
    }

    for name, value in thresholds.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                f"Invalid {name} threshold: {value}"
            )

    print(
        "Volatility threshold:",
        f"{volatility_threshold:.8f}",
    )

    print(
        "Magnitude threshold:",
        f"{magnitude_threshold:.8f}",
    )

    print(
        "Stability threshold:",
        f"{stability_threshold:.8f}",
    )

    print("\nSTEP 3: Calculating continuous risk indicators")

    # Ratios compare each observation with a threshold
    # calibrated using training-period data only.
    data["volatility_risk_ratio"] = (
        data["volatility_20d"].abs()
        / volatility_threshold
    )

    data["magnitude_risk_ratio"] = (
        data["random_forest_prediction"].abs()
        / magnitude_threshold
    )

    # The initial score uses only the two context checks.
    data["context_risk_score"] = (
        VOLATILITY_WEIGHT
        * data["volatility_risk_ratio"]
        + MAGNITUDE_WEIGHT
        * data["magnitude_risk_ratio"]
    )

    print("\nSTEP 4: Applying adaptive verification policy")

    # Both initial context checks are executed.
    data["volatility_probe_executed"] = 1
    data["magnitude_probe_executed"] = 1

    # High context risk: escalate immediately.
    high_risk = (
        data["context_risk_score"]
        >= HIGH_RISK_THRESHOLD
    )

    # Medium context risk: run stability verification.
    medium_risk = (
        (data["context_risk_score"] >= LOW_RISK_THRESHOLD)
        & (data["context_risk_score"] < HIGH_RISK_THRESHOLD)
    )

    # Low context risk: stop without stability verification.
    low_risk = (
        data["context_risk_score"]
        < LOW_RISK_THRESHOLD
    )

    data["stability_verification_executed"] = (
        medium_risk.astype("int8")
    )

    # Stability results are considered only when
    # the stability probe is actually executed.
    stability_positive = (
        data["prediction_stability_change"]
        > stability_threshold
    )

    confirmed_medium_risk = (
        medium_risk & stability_positive
    )

    data["controller_decision"] = "STOP_LOW_RISK"

    data.loc[
        medium_risk,
        "controller_decision"
    ] = "VERIFY_MEDIUM_RISK"

    data.loc[
        high_risk,
        "controller_decision"
    ] = "ESCALATE_HIGH_RISK"

    data.loc[
        confirmed_medium_risk,
        "controller_decision"
    ] = "ESCALATE_CONFIRMED_RISK"

    # Final escalation decision.
    data["controller_flag"] = (
        data["controller_decision"]
        .str.startswith("ESCALATE")
    ).astype("int8")

    print("\nSTEP 5: Calculating verification cost")

    data["verification_cost"] = (
        data["volatility_probe_executed"]
        + data["magnitude_probe_executed"]
        + data["stability_verification_executed"]
    ) * PROBE_COST

    total_cost = int(
        data["verification_cost"].sum()
    )

    total_observations = len(data)

    stability_executions = int(
        data["stability_verification_executed"].sum()
    )

    average_cost = (
        total_cost / total_observations
    )

    print("\nSTEP 6: Evaluating controller")

    metrics = calculate_metrics(
        data["material_failure"],
        data["controller_flag"],
    )

    metrics["total_verification_cost"] = total_cost

    metrics["average_cost_per_prediction"] = (
        average_cost
    )

    metrics["stability_verification_executions"] = (
        stability_executions
    )

    metrics["stability_verification_rate"] = (
        stability_executions / total_observations
    )

    metrics["cost_per_detected_failure"] = (
        total_cost / metrics["true_positives"]
        if metrics["true_positives"] > 0
        else None
    )

    print("\nDecision distribution:")

    for decision, count in (
        data["controller_decision"].value_counts().items()
    ):
        print(f"{decision}: {count:,}")

    print("\nPerformance metrics:")

    print("Precision:", f"{metrics['precision']:.4f}")
    print("Recall:", f"{metrics['recall']:.4f}")

    print(
        "False positive rate:",
        f"{metrics['false_positive_rate']:.4f}",
    )

    print(
        "Detected failures:",
        f"{metrics['true_positives']:,}",
    )

    print(
        "Stability executions:",
        f"{stability_executions:,}",
    )

    print(
        "Total verification cost:",
        f"{total_cost:,}",
    )

    print(
        "Average cost per prediction:",
        f"{average_cost:.4f}",
    )

    print(
        "Cost per detected failure:",
        metrics["cost_per_detected_failure"],
    )

    print("\nSTEP 7: Saving V3 outputs")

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
        "material_failure",
        "volatility_risk_ratio",
        "magnitude_risk_ratio",
        "context_risk_score",
        "prediction_stability_change",
        "volatility_probe_executed",
        "magnitude_probe_executed",
        "stability_verification_executed",
        "verification_cost",
        "controller_decision",
        "controller_flag",
    ]

    data[output_columns].to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    report = {
        "project": "FinTrust",

        "experiment": (
            "Adaptive Controller V3: "
            "Cost-aware continuous risk scoring"
        ),

        "evaluation_split": "validation",

        "test_set_used": False,

        "threshold_source": (
            "Training-only calibration thresholds "
            "from verification_probe_report.json."
        ),

        "risk_score": {
            "formula": (
                "0.50 * volatility_risk_ratio + "
                "0.50 * magnitude_risk_ratio"
            ),
            "volatility_weight": VOLATILITY_WEIGHT,
            "magnitude_weight": MAGNITUDE_WEIGHT,
        },

        "decision_thresholds": {
            "low_risk_threshold": LOW_RISK_THRESHOLD,
            "high_risk_threshold": HIGH_RISK_THRESHOLD,
        },

        "policy": {
            "low_risk": (
                "Stop after initial context checks."
            ),
            "medium_risk": (
                "Execute stability verification. "
                "Escalate if stability change exceeds "
                "the training-calibrated threshold."
            ),
            "high_risk": (
                "Escalate immediately after context checks."
            ),
        },

        "cost_model": {
            "volatility_probe_cost": PROBE_COST,
            "magnitude_probe_cost": PROBE_COST,
            "stability_probe_cost": PROBE_COST,
            "description": (
                "One unit per executed probe. This is a "
                "simplified cost assumption, not measured "
                "runtime or monetary cost."
            ),
        },

        "calibration_thresholds": thresholds,

        "performance": metrics,

        "limitations": [
            (
                "Risk-score weights and decision thresholds "
                "are predefined experimental settings."
            ),
            (
                "Validation labels are used only for "
                "performance evaluation, not controller decisions."
            ),
            (
                "The stability probe is precomputed in the "
                "input dataset; execution cost is simulated."
            ),
            (
                "The score uses two context indicators and "
                "the stability probe as a conditional check."
            ),
            (
                "Validation performance is not final test "
                "performance."
            ),
        ],

        "output_file": str(OUTPUT_PATH),
    }

    with open(REPORT_PATH, "w") as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\n" + "=" * 60)
    print("FINTRUST ADAPTIVE CONTROLLER V3 COMPLETED")
    print("=" * 60)

    print("Output:", OUTPUT_PATH)
    print("Report:", REPORT_PATH)

    print("\nValidation data only.")
    print("Test dataset has not been accessed.")


if __name__ == "__main__":
    main()
