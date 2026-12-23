
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "data" / "processed"
    / "validation_verification_probes.parquet"
)

OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "day2"

OUTPUT_PATH = (
    OUTPUT_DIR / "validation_adaptive_controller.parquet"
)

REPORT_PATH = (
    REPORT_DIR / "adaptive_controller_report.json"
)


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

    fpr = (
        fp / (fp + tn) if fp + tn else 0.0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fpr,
        "flagged_observations": int(predicted.sum()),
        "total_observations": int(len(predicted)),
    }


def main():

    print("\nSTEP 1: Loading validation probe dataset")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Required file not found: {INPUT_PATH}"
        )

    data = pd.read_parquet(INPUT_PATH)

    required_columns = [
        "date",
        "target_date",
        "symbol",
        "material_failure",
        "volatility_probe",
        "prediction_magnitude_probe",
        "prediction_stability_probe",
        "prediction_stability_change",
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    if data.empty:
        raise ValueError("Validation dataset is empty.")

    print("Validation observations:", f"{len(data):,}")

    print("\nSTEP 2: Initializing controller")

    # These two indicators are assumed to be available
    # as low-cost context checks.
    data["context_risk_count"] = (
        data["volatility_probe"].astype(int)
        + data["prediction_magnitude_probe"].astype(int)
    )

    # The stability probe is treated as an additional
    # verification operation with unit cost.
    data["stability_verification_executed"] = 0

    data["verification_cost"] = 0

    data["controller_decision"] = "STOP_LOW_RISK"

    print("\nSTEP 3: Applying adaptive verification policy")

    # Case 1:
    # Both initial risk indicators trigger.
    # Escalate immediately without another probe.
    strong_risk = data["context_risk_count"] == 2

    data.loc[
        strong_risk,
        "controller_decision"
    ] = "ESCALATE_HIGH_RISK"

    # Case 2:
    # Exactly one initial risk indicator triggers.
    # Run the stability verification probe.
    uncertain_risk = data["context_risk_count"] == 1

    data.loc[
        uncertain_risk,
        "stability_verification_executed"
    ] = 1

    data.loc[
        uncertain_risk,
        "verification_cost"
    ] = 1

    stability_positive = (
        data["prediction_stability_probe"] == 1
    )

    # Case 2a:
    # Stability confirms the risk.
    confirmed_risk = (
        uncertain_risk & stability_positive
    )

    data.loc[
        confirmed_risk,
        "controller_decision"
    ] = "ESCALATE_CONFIRMED_RISK"

    # Case 2b:
    # Stability does not confirm the risk.
    not_confirmed = (
        uncertain_risk & ~stability_positive
    )

    data.loc[
        not_confirmed,
        "controller_decision"
    ] = "STOP_AFTER_VERIFICATION"

    # Final controller output:
    # 1 = prediction escalated for further review
    # 0 = prediction not escalated
    data["controller_flag"] = (
        data["controller_decision"].str.startswith("ESCALATE")
    ).astype("int8")

    print("\nSTEP 4: Calculating controller performance")

    metrics = calculate_metrics(
        data["material_failure"],
        data["controller_flag"],
    )

    total_observations = len(data)

    stability_executions = int(
        data["stability_verification_executed"].sum()
    )

    total_cost = float(
        data["verification_cost"].sum()
    )

    average_cost = (
        total_cost / total_observations
        if total_observations else 0.0
    )

    cost_per_detected_failure = (
        total_cost / metrics["true_positives"]
        if metrics["true_positives"] > 0
        else None
    )

    metrics["stability_verification_executions"] = (
        stability_executions
    )

    metrics["total_verification_cost"] = total_cost

    metrics["average_verification_cost_per_prediction"] = (
        average_cost
    )

    metrics["cost_per_detected_failure"] = (
        cost_per_detected_failure
    )

    metrics["verification_rate"] = (
        stability_executions / total_observations
    )

    print("\nController decisions:")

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
        "Stability verifications:",
        f"{stability_executions:,}",
    )

    print(
        "Verification rate:",
        f"{metrics['verification_rate']:.4f}",
    )

    print(
        "Average cost per prediction:",
        f"{average_cost:.4f}",
    )

    print("\nSTEP 5: Saving controller results")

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
        "volatility_probe",
        "prediction_magnitude_probe",
        "prediction_stability_probe",
        "context_risk_count",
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
            "Initial context-driven adaptive "
            "verification controller"
        ),

        "evaluation_split": "validation",

        "test_set_used": False,

        "controller_policy": {
            "step_1": (
                "Evaluate volatility and prediction "
                "magnitude context indicators."
            ),
            "step_2": (
                "If both indicators trigger, escalate "
                "immediately."
            ),
            "step_3": (
                "If exactly one indicator triggers, "
                "execute stability verification."
            ),
            "step_4": (
                "If stability also triggers, escalate. "
                "Otherwise stop verification."
            ),
            "step_5": (
                "If neither initial indicator triggers, "
                "stop without additional verification."
            ),
        },

        "cost_assumptions": {
            "volatility_context_cost": 0,
            "prediction_magnitude_context_cost": 0,
            "stability_verification_cost": 1,
            "cost_interpretation": (
                "Unit-cost proxy, not measured runtime "
                "or actual monetary cost. The two initial "
                "context indicators are assumed to be "
                "available at negligible incremental cost."
            ),
        },

        "decision_distribution": {
            str(key): int(value)
            for key, value in (
                data["controller_decision"]
                .value_counts()
                .items()
            )
        },

        "performance": metrics,

        "limitations": [
            (
                "This is an initial rule-based controller, "
                "not a learned adaptive policy."
            ),
            (
                "The policy has not yet been optimized "
                "against verification budgets."
            ),
            (
                "The unit-cost assumption is illustrative "
                "and must be replaced or supplemented with "
                "measured probe runtime or resource costs."
            ),
            (
                "Validation results are for development "
                "and comparison, not final test performance."
            ),
            (
                "Material failure labels are used only "
                "for evaluation, never for controller decisions."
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

    print("\n" + "=" * 55)
    print("FINTRUST ADAPTIVE CONTROLLER COMPLETED")
    print("=" * 55)

    print("Output:", OUTPUT_PATH)
    print("Report:", REPORT_PATH)

    print("\nValidation data only.")
    print("Test dataset has not been accessed.")


if __name__ == "__main__":
    main()
