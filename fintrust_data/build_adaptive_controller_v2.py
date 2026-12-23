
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
    OUTPUT_DIR / "validation_adaptive_controller_v2.parquet"
)

REPORT_PATH = (
    REPORT_DIR / "adaptive_controller_v2_report.json"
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
    }


def main():

    print("\nSTEP 1: Loading validation probe dataset")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    data = pd.read_parquet(INPUT_PATH)

    required_columns = [
        "date",
        "target_date",
        "symbol",
        "material_failure",
        "volatility_probe",
        "prediction_magnitude_probe",
        "prediction_stability_probe",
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

    print("Observations:", f"{len(data):,}")

    print("\nSTEP 2: Calculating initial context risk")

    data["initial_risk_score"] = (
        data["volatility_probe"].astype(int)
        + data["prediction_magnitude_probe"].astype(int)
    )

    # Both initial context checks are executed.
    data["volatility_probe_executed"] = 1
    data["magnitude_probe_executed"] = 1

    print("\nSTEP 3: Applying V2 adaptive policy")

    # V2:
    # If either context signal triggers, escalate.
    immediate_escalation = (
        data["initial_risk_score"] >= 1
    )

    # Only investigate stability when neither initial
    # context indicator triggers.
    data["stability_verification_executed"] = (
        data["initial_risk_score"] == 0
    ).astype("int8")

    # The stability result is used only where the
    # stability verification would be executed.
    stability_confirms = (
        (data["stability_verification_executed"] == 1)
        & (data["prediction_stability_probe"] == 1)
    )

    data["controller_decision"] = "STOP_LOW_RISK"

    data.loc[
        immediate_escalation,
        "controller_decision"
    ] = "ESCALATE_CONTEXT_RISK"

    data.loc[
        stability_confirms,
        "controller_decision"
    ] = "ESCALATE_STABILITY_RISK"

    data.loc[
        (data["stability_verification_executed"] == 1)
        & (~stability_confirms),
        "controller_decision"
    ] = "STOP_AFTER_STABILITY_CHECK"

    data["controller_flag"] = (
        data["controller_decision"]
        .str.startswith("ESCALATE")
    ).astype("int8")

    print("\nSTEP 4: Calculating verification cost")

    # Equal unit-cost assumption:
    # volatility = 1
    # magnitude = 1
    # stability = 1, but only when executed.
    data["verification_cost"] = (
        data["volatility_probe_executed"]
        + data["magnitude_probe_executed"]
        + data["stability_verification_executed"]
    )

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

    print("\nSTEP 5: Evaluating controller")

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

    print("\nController decisions:")

    for decision, count in (
        data["controller_decision"].value_counts().items()
    ):
        print(f"{decision}: {count:,}")

    print("\nPerformance:")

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

    print("\nSTEP 6: Saving V2 results")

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
        "initial_risk_score",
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
            "Adaptive Controller V2: "
            "Context-first stability verification"
        ),

        "evaluation_split": "validation",

        "test_set_used": False,

        "policy": {
            "step_1": (
                "Execute volatility and prediction "
                "magnitude context checks."
            ),
            "step_2": (
                "If either context indicator triggers, "
                "escalate immediately."
            ),
            "step_3": (
                "If neither context indicator triggers, "
                "execute stability verification."
            ),
            "step_4": (
                "Escalate if stability verification triggers; "
                "otherwise stop."
            ),
        },

        "cost_assumptions": {
            "volatility_probe": 1,
            "prediction_magnitude_probe": 1,
            "prediction_stability_probe": 1,
            "description": (
                "One cost unit per executed probe. "
                "This is an assumed equal-cost model, "
                "not measured runtime or monetary cost."
            ),
        },

        "performance": metrics,

        "limitations": [
            (
                "This is a rule-based experimental policy, "
                "not a learned controller."
            ),
            (
                "Validation results are used for development "
                "and are not final test results."
            ),
            (
                "Probe outputs are precomputed in the input "
                "dataset. Execution cost is simulated from "
                "the policy and must be confirmed with "
                "instrumented runtime measurements."
            ),
            (
                "The stability probe is applied to low-context-"
                "risk observations only."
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
    print("FINTRUST ADAPTIVE CONTROLLER V2 COMPLETED")
    print("=" * 55)

    print("Output:", OUTPUT_PATH)
    print("Report:", REPORT_PATH)

    print("\nValidation data only.")
    print("Test dataset has not been accessed.")


if __name__ == "__main__":
    main()
