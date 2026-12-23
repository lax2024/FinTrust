
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

PROBE_PATH = (
    ROOT / "data" / "processed"
    / "validation_verification_probes.parquet"
)

CONTROLLER_PATH = (
    ROOT / "data" / "processed"
    / "validation_adaptive_controller.parquet"
)

OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "day2"

OUTPUT_PATH = (
    OUTPUT_DIR / "validation_strategy_comparison.parquet"
)

CSV_PATH = (
    REPORT_DIR / "verification_strategy_comparison.csv"
)

REPORT_PATH = (
    REPORT_DIR / "verification_strategy_comparison.json"
)

RANDOM_STATE = 42


def calculate_metrics(labels, decisions, cost):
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

    total = len(labels)
    detected = tp

    return {
        "observations": int(total),
        "detected_failures": tp,
        "false_alarms": fp,
        "missed_failures": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fpr,
        "flag_rate": float(predicted.mean()),
        "total_probe_cost": int(cost),
        "average_cost_per_prediction": float(cost / total),
        "cost_per_detected_failure": (
            float(cost / detected) if detected else None
        ),
    }


def main():

    print("\nSTEP 1: Loading validation datasets")

    for path in [PROBE_PATH, CONTROLLER_PATH]:
        if not path.exists():
            raise FileNotFoundError(path)

    probes = pd.read_parquet(PROBE_PATH)
    controller = pd.read_parquet(CONTROLLER_PATH)

    keys = ["date", "target_date", "symbol"]

    required_probe_columns = keys + [
        "material_failure",
        "volatility_probe",
        "prediction_magnitude_probe",
        "prediction_stability_probe",
    ]

    required_controller_columns = keys + [
        "controller_flag",
        "stability_verification_executed",
    ]

    for column in required_probe_columns:
        if column not in probes.columns:
            raise ValueError(
                f"Missing probe column: {column}"
            )

    for column in required_controller_columns:
        if column not in controller.columns:
            raise ValueError(
                f"Missing controller column: {column}"
            )

    for frame in [probes, controller]:
        frame["date"] = pd.to_datetime(frame["date"])
        frame["target_date"] = pd.to_datetime(
            frame["target_date"]
        )

    if probes.duplicated(keys).any():
        raise ValueError("Duplicate observations in probe dataset.")

    if controller.duplicated(keys).any():
        raise ValueError("Duplicate observations in controller dataset.")

    data = probes.merge(
        controller[
            keys + [
                "controller_flag",
                "stability_verification_executed",
            ]
        ],
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(probes):
        raise ValueError(
            "Controller and probe datasets do not match."
        )

    if data["material_failure"].isna().any():
        raise ValueError("Missing failure labels.")

    print("Matched observations:", f"{len(data):,}")

    labels = data["material_failure"].astype("int8")

    volatility = data["volatility_probe"].astype(bool)
    magnitude = data["prediction_magnitude_probe"].astype(bool)
    stability = data["prediction_stability_probe"].astype(bool)

    n = len(data)

    print("\nSTEP 2: Preparing verification strategies")

    # -------------------------------------------------
    # Strategy 1: No verification
    # -------------------------------------------------

    no_verification = np.zeros(n, dtype="int8")
    no_verification_cost = 0

    # -------------------------------------------------
    # Strategy 2: Full verification
    # Execute all three probes for every observation.
    # -------------------------------------------------

    full_verification = (
        volatility | magnitude | stability
    ).astype("int8")

    full_verification_cost = 3 * n

    # -------------------------------------------------
    # Strategy 3: Fixed-order verification
    #
    # Order:
    # 1. Volatility
    # 2. Prediction magnitude
    # 3. Prediction stability
    #
    # Stop after the first positive probe.
    # -------------------------------------------------

    fixed_decision = np.zeros(n, dtype="int8")

    fixed_cost = np.ones(n, dtype="int8")

    fixed_decision[volatility] = 1

    # Run magnitude only if volatility did not trigger.
    run_magnitude = ~volatility

    fixed_cost[run_magnitude] += 1

    fixed_decision[
        run_magnitude & magnitude
    ] = 1

    # Run stability only if both previous probes
    # did not trigger.
    run_stability = (
        ~volatility & ~magnitude
    )

    fixed_cost[run_stability] += 1

    fixed_decision[
        run_stability & stability
    ] = 1

    fixed_verification_cost = int(fixed_cost.sum())

    # -------------------------------------------------
    # Strategy 4: Random verification
    #
    # Randomly select individual probe executions
    # with the exact same total probe budget as the
    # adaptive controller.
    # -------------------------------------------------

    adaptive_stability_executions = int(
        data["stability_verification_executed"].sum()
    )

    # The adaptive controller checks volatility and
    # magnitude for every observation.
    adaptive_probe_budget = (
        2 * n + adaptive_stability_executions
    )

    total_possible_probe_executions = 3 * n

    if adaptive_probe_budget > total_possible_probe_executions:
        raise ValueError("Invalid adaptive probe budget.")

    rng = np.random.default_rng(RANDOM_STATE)

    random_indices = rng.choice(
        total_possible_probe_executions,
        size=adaptive_probe_budget,
        replace=False,
    )

    random_execution_mask = np.zeros(
        total_possible_probe_executions,
        dtype=bool,
    )

    random_execution_mask[random_indices] = True

    random_execution_mask = random_execution_mask.reshape(
        n, 3
    )

    probe_values = np.column_stack([
        volatility.to_numpy(),
        magnitude.to_numpy(),
        stability.to_numpy(),
    ])

    random_decision = (
        random_execution_mask & probe_values
    ).any(axis=1).astype("int8")

    random_verification_cost = int(
        random_execution_mask.sum()
    )

    # -------------------------------------------------
    # Strategy 5: FinTrust adaptive controller
    # Use the previously generated controller output.
    # -------------------------------------------------

    adaptive_decision = data[
        "controller_flag"
    ].astype("int8").to_numpy()

    adaptive_verification_cost = adaptive_probe_budget

    print("Adaptive probe budget:", f"{adaptive_probe_budget:,}")
    print(
        "Random probe budget:",
        f"{random_verification_cost:,}",
    )

    print("\nSTEP 3: Calculating performance")

    strategies = {
        "no_verification": (
            no_verification,
            no_verification_cost,
        ),
        "full_verification": (
            full_verification,
            full_verification_cost,
        ),
        "fixed_order_verification": (
            fixed_decision,
            fixed_verification_cost,
        ),
        "random_matched_budget": (
            random_decision,
            random_verification_cost,
        ),
        "fintrust_adaptive": (
            adaptive_decision,
            adaptive_verification_cost,
        ),
    }

    results = {}

    for name, (decision, cost) in strategies.items():

        metrics = calculate_metrics(
            labels,
            decision,
            cost,
        )

        results[name] = metrics

        print(f"\n{name}")

        print("Recall:", f"{metrics['recall']:.4f}")
        print("Precision:", f"{metrics['precision']:.4f}")

        print(
            "False positive rate:",
            f"{metrics['false_positive_rate']:.4f}",
        )

        print(
            "Average cost per prediction:",
            f"{metrics['average_cost_per_prediction']:.4f}",
        )

        print(
            "Cost per detected failure:",
            metrics["cost_per_detected_failure"],
        )

    print("\nSTEP 4: Preparing comparison table")

    comparison = pd.DataFrame(results).T
    comparison.index.name = "strategy"

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison.to_csv(CSV_PATH)

    # Save individual strategy decisions.
    data["no_verification_decision"] = no_verification
    data["full_verification_decision"] = full_verification
    data["fixed_order_decision"] = fixed_decision
    data["random_matched_budget_decision"] = random_decision
    data["fintrust_adaptive_decision"] = adaptive_decision

    data.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    report = {
        "project": "FinTrust",
        "experiment": "Verification strategy comparison",
        "evaluation_split": "validation",
        "test_set_used": False,

        "random_state": RANDOM_STATE,

        "cost_model": {
            "volatility_probe_cost": 1,
            "prediction_magnitude_probe_cost": 1,
            "prediction_stability_probe_cost": 1,
            "description": (
                "Each executed probe is assigned one unit "
                "of cost. This is a simplified equal-cost "
                "model, not measured runtime or monetary cost."
            ),
        },

        "random_strategy": {
            "method": (
                "Randomly samples individual probe executions "
                "without replacement across all observations."
            ),
            "matched_probe_budget": int(
                adaptive_probe_budget
            ),
        },

        "fixed_order_strategy": {
            "order": [
                "volatility",
                "prediction_magnitude",
                "prediction_stability",
            ],
            "stopping_rule": (
                "Stop after the first positive probe."
            ),
        },

        "adaptive_strategy": {
            "description": (
                "Uses the existing FinTrust controller "
                "decisions and its executed probe count."
            ),
            "probe_budget": int(
                adaptive_probe_budget
            ),
        },

        "results": results,

        "limitations": [
            (
                "The comparison uses validation data and "
                "must not be reported as final test performance."
            ),
            (
                "The random strategy matches total probe "
                "executions, not the number of unique "
                "observations investigated."
            ),
            (
                "Equal unit costs are an initial assumption. "
                "Actual execution costs should also be measured."
            ),
            (
                "The fixed-order strategy stops at the first "
                "positive probe and therefore does not execute "
                "all three probes on every observation."
            ),
        ],

        "output_files": {
            "comparison_csv": str(CSV_PATH),
            "decision_dataset": str(OUTPUT_PATH),
        },
    }

    with open(REPORT_PATH, "w") as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\nSTEP 5: Saving comparison")

    print("\nComparison table:")
    print(
        comparison[
            [
                "recall",
                "precision",
                "false_positive_rate",
                "total_probe_cost",
                "average_cost_per_prediction",
                "cost_per_detected_failure",
            ]
        ].to_string()
    )

    print("\n" + "=" * 60)
    print("FINTRUST STRATEGY COMPARISON COMPLETED")
    print("=" * 60)

    print("CSV:", CSV_PATH)
    print("Report:", REPORT_PATH)
    print("Decision dataset:", OUTPUT_PATH)

    print("\nValidation data only.")
    print("Test dataset has not been accessed.")


if __name__ == "__main__":
    main()
