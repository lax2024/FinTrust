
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

GRID_PATH = (
    REPORT_DIR / "controller_optimization_grid.csv"
)

SUMMARY_PATH = (
    REPORT_DIR / "controller_optimization_summary.json"
)

SELECTED_PATH = (
    OUTPUT_DIR / "validation_optimized_controller.parquet"
)

RANDOM_STATE = 42

# Predefined search space.
# Weights always sum to 1.
VOLATILITY_WEIGHTS = [0.25, 0.50, 0.75]

LOW_THRESHOLDS = [
    0.50, 0.75, 1.00, 1.25, 1.50
]

HIGH_THRESHOLDS = [
    1.25, 1.50, 1.75, 2.00, 2.50, 3.00, 4.00
]

# Maximum average probe executions per prediction.
# Every policy executes two initial probes.
AVERAGE_COST_BUDGETS = [
    2.00, 2.20, 2.40, 2.60, 2.80, 3.00
]

MAX_FALSE_POSITIVE_RATE = 0.10


def calculate_metrics(labels, decisions):
    actual = np.asarray(labels).astype(bool)
    predicted = np.asarray(decisions).astype(bool)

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


def evaluate_policy(
    data,
    volatility_weight,
    low_threshold,
    high_threshold,
):
    magnitude_weight = 1.0 - volatility_weight

    # Continuous context-risk score.
    score = (
        volatility_weight
        * data["volatility_risk_ratio"].to_numpy()
        + magnitude_weight
        * data["magnitude_risk_ratio"].to_numpy()
    )

    # High risk: escalate immediately.
    high_risk = score >= high_threshold

    # Medium risk: execute stability verification.
    medium_risk = (
        (score >= low_threshold)
        & (score < high_threshold)
    )

    # Low risk: stop after the two initial checks.
    stability = (
        data["prediction_stability_change"].to_numpy()
        > data.attrs["stability_threshold"]
    )

    # Stability is relevant only if it is executed.
    escalation = (
        high_risk
        | (medium_risk & stability)
    )

    # Two initial probes always execute.
    # Stability executes only for medium-risk cases.
    total_cost = (
        2 * len(data)
        + int(medium_risk.sum())
    )

    average_cost = total_cost / len(data)

    metrics = calculate_metrics(
        data["material_failure"].to_numpy(),
        escalation,
    )

    metrics.update({
        "volatility_weight": float(volatility_weight),
        "magnitude_weight": float(magnitude_weight),
        "low_threshold": float(low_threshold),
        "high_threshold": float(high_threshold),
        "stability_executions": int(medium_risk.sum()),
        "total_probe_cost": int(total_cost),
        "average_cost_per_prediction": float(average_cost),
        "cost_per_detected_failure": (
            float(total_cost / metrics["true_positives"])
            if metrics["true_positives"] > 0
            else None
        ),
        "escalation_rate": float(escalation.mean()),
    })

    return metrics, score, medium_risk, escalation


def random_matched_budget(data, total_cost, seed):
    """
    Random baseline:
    Randomly allocate the same total number of individual
    probe executions as the candidate adaptive policy.

    An observation is flagged if any randomly executed
    probe returns a positive signal.
    """

    n = len(data)
    total_possible = 3 * n

    if total_cost > total_possible:
        raise ValueError("Random budget exceeds available probes.")

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        total_possible,
        size=total_cost,
        replace=False,
    )

    execution_mask = np.zeros(
        total_possible,
        dtype=bool,
    )

    execution_mask[selected] = True

    execution_mask = execution_mask.reshape(n, 3)

    signals = np.column_stack([
        data["volatility_probe"].to_numpy().astype(bool),
        data["prediction_magnitude_probe"].to_numpy().astype(bool),
        data["prediction_stability_probe"].to_numpy().astype(bool),
    ])

    decisions = (
        execution_mask & signals
    ).any(axis=1)

    return decisions, int(execution_mask.sum())


def select_policy(candidates, budget):
    eligible = candidates[
        candidates["average_cost_per_prediction"] <= budget + 1e-12
    ].copy()

    if eligible.empty:
        return None, "no_policy_within_budget"

    constrained = eligible[
        eligible["false_positive_rate"]
        <= MAX_FALSE_POSITIVE_RATE
    ]

    if not constrained.empty:
        selected = constrained.sort_values(
            by=[
                "recall",
                "precision",
                "average_cost_per_prediction",
            ],
            ascending=[False, False, True],
        ).iloc[0]

        return selected, "recall_maximized_under_fpr_constraint"

    selected = eligible.sort_values(
        by=[
            "recall",
            "precision",
            "average_cost_per_prediction",
        ],
        ascending=[False, False, True],
    ).iloc[0]

    return selected, "no_policy_met_fpr_constraint"


def main():

    print("\nSTEP 1: Loading validation data")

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
        "volatility_20d",
        "random_forest_prediction",
        "prediction_stability_change",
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

    if data.duplicated(
        ["date", "target_date", "symbol"]
    ).any():
        raise ValueError("Duplicate validation observations.")

    print("Validation observations:", f"{len(data):,}")

    print("\nSTEP 2: Loading training-calibrated thresholds")

    volatility_threshold = float(
        calibration_report["volatility_threshold"]
    )

    magnitude_threshold = float(
        calibration_report["prediction_magnitude_threshold"]
    )

    stability_threshold = float(
        calibration_report["stability_threshold"]
    )

    if min(
        volatility_threshold,
        magnitude_threshold,
        stability_threshold,
    ) <= 0:
        raise ValueError("Invalid calibration threshold.")

    data["volatility_risk_ratio"] = (
        data["volatility_20d"].abs()
        / volatility_threshold
    )

    data["magnitude_risk_ratio"] = (
        data["random_forest_prediction"].abs()
        / magnitude_threshold
    )

    data.attrs["stability_threshold"] = stability_threshold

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

    print("\nSTEP 3: Searching controller configurations")

    candidates = []

    for volatility_weight in VOLATILITY_WEIGHTS:

        for low_threshold in LOW_THRESHOLDS:

            for high_threshold in HIGH_THRESHOLDS:

                if high_threshold <= low_threshold:
                    continue

                metrics, score, medium, decisions = (
                    evaluate_policy(
                        data,
                        volatility_weight,
                        low_threshold,
                        high_threshold,
                    )
                )

                candidates.append(metrics)

    candidate_df = pd.DataFrame(candidates)

    if candidate_df.empty:
        raise ValueError("No valid controller configurations.")

    print(
        "Configurations evaluated:",
        f"{len(candidate_df):,}",
    )

    print("\nSTEP 4: Selecting policies at each budget")

    budget_results = {}
    selected_policies = []

    for budget in AVERAGE_COST_BUDGETS:

        selected, selection_method = select_policy(
            candidate_df,
            budget,
        )

        if selected is None:
            budget_results[str(budget)] = {
                "selection_method": selection_method
            }
            continue

        selected = selected.to_dict()

        # Reconstruct the selected policy's decisions.
        _, _, medium, decisions = evaluate_policy(
            data,
            selected["volatility_weight"],
            selected["low_threshold"],
            selected["high_threshold"],
        )

        random_decisions, random_cost = random_matched_budget(
            data,
            int(selected["total_probe_cost"]),
            seed=RANDOM_STATE + int(budget * 100),
        )

        random_metrics = calculate_metrics(
            data["material_failure"],
            random_decisions,
        )

        random_metrics["total_probe_cost"] = random_cost
        random_metrics["average_cost_per_prediction"] = (
            random_cost / len(data)
        )

        random_metrics["cost_per_detected_failure"] = (
            random_cost / random_metrics["true_positives"]
            if random_metrics["true_positives"] > 0
            else None
        )

        budget_results[str(budget)] = {
            "selection_method": selection_method,
            "selected_policy": selected,
            "random_matched_budget": random_metrics,
            "recall_difference_vs_random": (
                selected["recall"] - random_metrics["recall"]
            ),
            "precision_difference_vs_random": (
                selected["precision"] - random_metrics["precision"]
            ),
        }

        selected_policies.append({
            "budget": budget,
            "selection_method": selection_method,
            **selected,
            "random_recall": random_metrics["recall"],
            "random_precision": random_metrics["precision"],
            "random_fpr": random_metrics["false_positive_rate"],
        })

        print(f"\nAverage cost budget: {budget:.2f}")

        print(
            "Selected weights:",
            f"volatility={selected['volatility_weight']:.2f},",
            f"magnitude={selected['magnitude_weight']:.2f}",
        )

        print(
            "Selected thresholds:",
            f"low={selected['low_threshold']:.2f},",
            f"high={selected['high_threshold']:.2f}",
        )

        print(
            "Adaptive recall:",
            f"{selected['recall']:.4f}",
        )

        print(
            "Random matched-budget recall:",
            f"{random_metrics['recall']:.4f}",
        )

        print(
            "Adaptive FPR:",
            f"{selected['false_positive_rate']:.4f}",
        )

        print(
            "Adaptive average cost:",
            f"{selected['average_cost_per_prediction']:.4f}",
        )

    print("\nSTEP 5: Selecting one final validation policy")

    feasible = candidate_df[
        candidate_df["average_cost_per_prediction"] <= 2.40 + 1e-12
    ].copy()

    feasible_constrained = feasible[
        feasible["false_positive_rate"]
        <= MAX_FALSE_POSITIVE_RATE
    ]

    if not feasible_constrained.empty:
        final_selection = feasible_constrained.sort_values(
            by=[
                "recall",
                "precision",
                "average_cost_per_prediction",
            ],
            ascending=[False, False, True],
        ).iloc[0]

        final_selection_method = (
            "Maximum recall under average cost 2.40 "
            "and false-positive rate <= 10%."
        )

    elif not feasible.empty:
        final_selection = feasible.sort_values(
            by=[
                "recall",
                "precision",
                "average_cost_per_prediction",
            ],
            ascending=[False, False, True],
        ).iloc[0]

        final_selection_method = (
            "No policy met the 10% false-positive constraint. "
            "Selected maximum recall under average cost 2.40."
        )

    else:
        final_selection = candidate_df.sort_values(
            by="average_cost_per_prediction"
        ).iloc[0]

        final_selection_method = (
            "No policy fit the 2.40 cost budget. "
            "Selected the lowest-cost candidate."
        )

    final_selection = final_selection.to_dict()

    _, _, final_medium, final_decisions = evaluate_policy(
        data,
        final_selection["volatility_weight"],
        final_selection["low_threshold"],
        final_selection["high_threshold"],
    )

    print(
        "Selected recall:",
        f"{final_selection['recall']:.4f}",
    )

    print(
        "Selected precision:",
        f"{final_selection['precision']:.4f}",
    )

    print(
        "Selected FPR:",
        f"{final_selection['false_positive_rate']:.4f}",
    )

    print(
        "Selected average cost:",
        f"{final_selection['average_cost_per_prediction']:.4f}",
    )

    print("\nSTEP 6: Saving optimization results")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    candidate_df.to_csv(
        GRID_PATH,
        index=False,
    )

    selected_data = data[
        [
            "date",
            "target_date",
            "symbol",
            "material_failure",
            "volatility_risk_ratio",
            "magnitude_risk_ratio",
            "prediction_stability_change",
        ]
    ].copy()

    selected_data["context_risk_score"] = (
        final_selection["volatility_weight"]
        * selected_data["volatility_risk_ratio"]
        + final_selection["magnitude_weight"]
        * selected_data["magnitude_risk_ratio"]
    )

    selected_data["stability_verification_executed"] = (
        final_medium.astype("int8")
    )

    selected_data["controller_flag"] = (
        final_decisions.astype("int8")
    )

    selected_data["controller_decision"] = np.select(
        [
            final_decisions,
            final_medium,
        ],
        [
            "ESCALATE",
            "VERIFY_MEDIUM_RISK",
        ],
        default="STOP_LOW_RISK",
    )

    selected_data["verification_cost"] = (
        2 + final_medium.astype("int8")
    )

    selected_data.to_parquet(
        SELECTED_PATH,
        index=False,
    )

    summary = {
        "project": "FinTrust",
        "experiment": "Validation-based adaptive controller optimization",
        "evaluation_split": "validation",
        "test_set_used": False,

        "validation_observations": int(len(data)),

        "calibration_source": (
            "Training-only thresholds from the verification probe report."
        ),

        "search_space": {
            "volatility_weights": VOLATILITY_WEIGHTS,
            "magnitude_weights": [
                1.0 - weight
                for weight in VOLATILITY_WEIGHTS
            ],
            "low_thresholds": LOW_THRESHOLDS,
            "high_thresholds": HIGH_THRESHOLDS,
            "average_cost_budgets": AVERAGE_COST_BUDGETS,
        },

        "selection_rule": {
            "primary_metric": "recall",
            "false_positive_rate_constraint": MAX_FALSE_POSITIVE_RATE,
            "final_average_cost_budget": 2.40,
            "description": final_selection_method,
        },

        "selected_policy": final_selection,

        "budget_results": budget_results,

        "limitations": [
            (
                "The validation labels are used for policy selection. "
                "The resulting validation performance is therefore "
                "not an unbiased estimate of generalization."
            ),
            (
                "The test set must remain untouched until the "
                "selected policy and all baselines are frozen."
            ),
            (
                "Each probe is assigned one unit of cost. "
                "Actual runtime and resource costs are not measured."
            ),
            (
                "The random baseline uses one reproducible random "
                "allocation per budget. Repeated random seeds and "
                "confidence intervals should be added for a final "
                "research comparison."
            ),
            (
                "This search optimizes a limited rule-based policy "
                "family, not every possible adaptive controller."
            ),
        ],

        "output_files": {
            "candidate_grid": str(GRID_PATH),
            "selected_validation_dataset": str(SELECTED_PATH),
        },
    }

    with open(SUMMARY_PATH, "w") as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 60)
    print("FINTRUST CONTROLLER OPTIMIZATION COMPLETED")
    print("=" * 60)

    print("Candidate grid:", GRID_PATH)
    print("Summary:", SUMMARY_PATH)
    print("Selected decisions:", SELECTED_PATH)

    print("\nValidation data only.")
    print("Test dataset has not been accessed.")


if __name__ == "__main__":
    main()
