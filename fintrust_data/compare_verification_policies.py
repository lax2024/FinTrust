

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

PROBE_PATH = (
    ROOT / "data" / "processed"
    / "validation_verification_probes.parquet"
)

HOLDOUT_PATH = (
    ROOT / "data" / "processed"
    / "validation_temporal_holdout_results.parquet"
)

PROBE_REPORT_PATH = (
    ROOT / "reports" / "day2"
    / "verification_probe_report.json"
)

REPORT_DIR = ROOT / "reports" / "day2"

SUMMARY_PATH = (
    REPORT_DIR / "verification_policy_comparison.json"
)

RESULTS_PATH = (
    REPORT_DIR / "verification_policy_comparison.csv"
)

BUDGET_RESULTS_PATH = (
    REPORT_DIR / "budget_aware_policy_comparison.csv"
)

SEQUENTIAL_RESULTS_PATH = (
    REPORT_DIR / "sequential_policy_comparison.csv"
)

RANDOM_SEQUENTIAL_PATH = (
    REPORT_DIR / "random_sequential_policy_runs.csv"
)

RANDOM_SEEDS = 100
RANDOM_STATE = 42

AVERAGE_COST_BUDGETS = [
    1.00, 1.25, 1.50, 1.75, 2.00,
    2.25, 2.50, 2.75, 3.00
]


def calculate_metrics(labels, decisions):

    actual = np.asarray(labels).astype(bool)
    predicted = np.asarray(decisions).astype(bool)

    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0

    return {
        "observations": int(len(actual)),
        "actual_failures": int(actual.sum()),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fpr,
        "flagged_observations": int(predicted.sum()),
    }


def add_cost_metrics(metrics, total_cost, n):

    metrics["total_probe_cost"] = int(total_cost)
    metrics["average_cost"] = float(total_cost / n)

    metrics["cost_per_detected_failure"] = (
        float(total_cost / metrics["true_positives"])
        if metrics["true_positives"] > 0
        else None
    )

    return metrics


def sequential_policy(data, order):

    signals = {
        "volatility": data["volatility_probe"].to_numpy().astype(bool),
        "magnitude": data["prediction_magnitude_probe"].to_numpy().astype(bool),
        "stability": data["prediction_stability_probe"].to_numpy().astype(bool),
    }

    n = len(data)

    active = np.ones(n, dtype=bool)
    decisions = np.zeros(n, dtype=bool)
    costs = np.zeros(n, dtype=np.int8)

    for probe_name in order:

        current_signal = signals[probe_name]

        executed = active.copy()

        costs[executed] += 1

        positive = executed & current_signal

        decisions[positive] = True

        active[positive] = False

    total_cost = int(costs.sum())

    metrics = calculate_metrics(
        data["material_failure"],
        decisions,
    )

    add_cost_metrics(metrics, total_cost, n)

    return metrics, decisions, costs


def random_sequential_policy(data, seed):

    rng = np.random.default_rng(seed)

    signals = np.column_stack([
        data["volatility_probe"].to_numpy().astype(bool),
        data["prediction_magnitude_probe"].to_numpy().astype(bool),
        data["prediction_stability_probe"].to_numpy().astype(bool),
    ])

    n = len(data)

    decisions = np.zeros(n, dtype=bool)
    costs = np.zeros(n, dtype=np.int8)

    orders = np.argsort(
        rng.random((n, 3)),
        axis=1,
    )

    for i in range(n):

        for probe_index in orders[i]:

            costs[i] += 1

            if signals[i, probe_index]:
                decisions[i] = True
                break

    total_cost = int(costs.sum())

    metrics = calculate_metrics(
        data["material_failure"],
        decisions,
    )

    add_cost_metrics(metrics, total_cost, n)

    return metrics, decisions, costs


def full_verification_policy(data):

    signals = np.column_stack([
        data["volatility_probe"].to_numpy().astype(bool),
        data["prediction_magnitude_probe"].to_numpy().astype(bool),
        data["prediction_stability_probe"].to_numpy().astype(bool),
    ])

    decisions = signals.any(axis=1)

    total_cost = 3 * len(data)

    metrics = calculate_metrics(
        data["material_failure"],
        decisions,
    )

    add_cost_metrics(metrics, total_cost, len(data))

    return metrics, decisions


def single_probe_policy(data, probe_name, column):

    decisions = data[column].to_numpy().astype(bool)

    metrics = calculate_metrics(
        data["material_failure"],
        decisions,
    )

    add_cost_metrics(
        metrics,
        len(data),
        len(data),
    )

    metrics["policy"] = probe_name

    return metrics


def selective_full_verification(
    data,
    ranking_score,
    average_cost_budget,
    seed=None,
    random_selection=False,
):

    n = len(data)

    number_selected = min(
        n,
        int(np.floor(average_cost_budget * n / 3)),
    )

    if random_selection:

        rng = np.random.default_rng(seed)

        selected_indices = rng.choice(
            n,
            size=number_selected,
            replace=False,
        )

    else:

        scores = np.asarray(ranking_score)

        if len(scores) != n:
            raise ValueError(
                "Ranking score length does not match dataset."
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                "Ranking scores contain missing or infinite values."
            )

        if number_selected > 0:

            selected_indices = np.argpartition(
                scores,
                -number_selected,
            )[-number_selected:]

        else:

            selected_indices = np.array([], dtype=int)

    selected_mask = np.zeros(n, dtype=bool)
    selected_mask[selected_indices] = True

    signals = np.column_stack([
        data["volatility_probe"].to_numpy().astype(bool),
        data["prediction_magnitude_probe"].to_numpy().astype(bool),
        data["prediction_stability_probe"].to_numpy().astype(bool),
    ])

    decisions = np.zeros(n, dtype=bool)

    if number_selected > 0:

        decisions[selected_mask] = (
            signals[selected_mask].any(axis=1)
        )

    total_cost = 3 * number_selected

    metrics = calculate_metrics(
        data["material_failure"],
        decisions,
    )

    add_cost_metrics(metrics, total_cost, n)

    metrics["budget_requested"] = float(average_cost_budget)
    metrics["observations_fully_verified"] = int(number_selected)
    metrics["verification_coverage"] = float(selected_mask.mean())

    return metrics, decisions, selected_mask


def main():

    print("\nSTEP 1: Loading holdout and probe data")

    for path in [
        PROBE_PATH,
        HOLDOUT_PATH,
        PROBE_REPORT_PATH,
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    probes = pd.read_parquet(PROBE_PATH)
    holdout = pd.read_parquet(HOLDOUT_PATH)

    with open(PROBE_REPORT_PATH, "r") as file:
        probe_report = json.load(file)

    merge_keys = [
        "date",
        "target_date",
        "symbol",
    ]

    required_probe_columns = merge_keys + [
        "material_failure",
        "volatility_20d",
        "random_forest_prediction",
        "prediction_stability_change",
        "volatility_probe",
        "prediction_magnitude_probe",
        "prediction_stability_probe",
    ]

    missing = [
        col for col in required_probe_columns
        if col not in probes.columns
    ]

    if missing:
        raise ValueError(
            f"Missing probe columns: {missing}"
        )

    missing_holdout = [
        col for col in merge_keys + ["material_failure"]
        if col not in holdout.columns
    ]

    if missing_holdout:
        raise ValueError(
            f"Missing holdout columns: {missing_holdout}"
        )

    # IMPORTANT:
    # Only date and target_date are datetime columns.
    # Symbol is an identifier and must remain a string.

    date_columns = [
        "date",
        "target_date",
    ]

    for col in date_columns:

        probes[col] = pd.to_datetime(
            probes[col],
            errors="raise",
        )

        holdout[col] = pd.to_datetime(
            holdout[col],
            errors="raise",
        )

    probes["symbol"] = probes["symbol"].astype(str)
    holdout["symbol"] = holdout["symbol"].astype(str)

    if probes.duplicated(merge_keys).any():
        raise ValueError(
            "Duplicate probe records found for merge keys."
        )

    if holdout.duplicated(merge_keys).any():
        raise ValueError(
            "Duplicate holdout records found for merge keys."
        )

    print("Probe rows:", f"{len(probes):,}")
    print("Holdout rows:", f"{len(holdout):,}")

    print("\nSTEP 2: Matching holdout observations")

    data = holdout[
        merge_keys + ["material_failure"]
    ].merge(
        probes[required_probe_columns],
        on=merge_keys,
        how="left",
        validate="one_to_one",
        indicator=True,
        suffixes=("_holdout", "_probe"),
    )

    unmatched = int(
        (data["_merge"] != "both").sum()
    )

    if unmatched > 0:
        raise ValueError(
            f"{unmatched:,} holdout observations have no matching probe record."
        )

    if data["material_failure_probe"].isna().any():
        raise ValueError(
            "Probe failure labels contain missing values."
        )

    if not np.array_equal(
        data["material_failure_holdout"].to_numpy(),
        data["material_failure_probe"].to_numpy(),
    ):
        raise ValueError(
            "Failure labels differ between holdout and probe data."
        )

    data["material_failure"] = (
        data["material_failure_holdout"]
    )

    data = data.drop(
        columns=[
            "_merge",
            "material_failure_holdout",
            "material_failure_probe",
        ]
    )

    if data[
        [
            "volatility_probe",
            "prediction_magnitude_probe",
            "prediction_stability_probe",
        ]
    ].isna().any().any():

        raise ValueError(
            "Missing probe outputs in holdout."
        )

    print(
        "Matched holdout observations:",
        f"{len(data):,}",
    )

    print(
        "Holdout failure rate:",
        f"{data['material_failure'].mean():.4%}",
    )

    print("\nSTEP 3: Creating risk-ranking scores")

    volatility_threshold = float(
        probe_report["volatility_threshold"]
    )

    magnitude_threshold = float(
        probe_report["prediction_magnitude_threshold"]
    )

    stability_threshold = float(
        probe_report["stability_threshold"]
    )

    if min(
        volatility_threshold,
        magnitude_threshold,
        stability_threshold,
    ) <= 0:

        raise ValueError(
            "Calibration thresholds must be positive."
        )

    data["volatility_risk_ratio"] = (
        data["volatility_20d"].abs()
        / volatility_threshold
    )

    data["magnitude_risk_ratio"] = (
        data["random_forest_prediction"].abs()
        / magnitude_threshold
    )

    data["stability_risk_ratio"] = (
        data["prediction_stability_change"].abs()
        / stability_threshold
    )

    data["combined_context_score"] = (
        data["volatility_risk_ratio"]
        + data["magnitude_risk_ratio"]
    ) / 2

    data["combined_probe_signal_score"] = (
        data["volatility_probe"].astype(float)
        + data["prediction_magnitude_probe"].astype(float)
        + data["prediction_stability_probe"].astype(float)
    )

    if not np.isfinite(
        data[
            [
                "volatility_risk_ratio",
                "magnitude_risk_ratio",
                "stability_risk_ratio",
                "combined_context_score",
                "combined_probe_signal_score",
            ]
        ].to_numpy()
    ).all():

        raise ValueError(
            "Risk scores contain missing or infinite values."
        )

    print("\nSTEP 4: Single-probe and full-verification baselines")

    records = []

    probe_definitions = [
        ("Volatility only", "volatility_probe"),
        ("Magnitude only", "prediction_magnitude_probe"),
        ("Stability only", "prediction_stability_probe"),
    ]

    for name, column in probe_definitions:

        metrics = single_probe_policy(
            data,
            name,
            column,
        )

        records.append(metrics)

        print(
            name,
            "| Recall:",
            f"{metrics['recall']:.4f}",
            "| Precision:",
            f"{metrics['precision']:.4f}",
        )

    full_metrics, _ = full_verification_policy(data)

    full_metrics["policy"] = "Full verification"

    records.append(full_metrics)

    print(
        "Full verification",
        "| Recall:",
        f"{full_metrics['recall']:.4f}",
        "| Average cost:",
        f"{full_metrics['average_cost']:.4f}",
    )

    print("\nSTEP 5: Sequential stopping policies")

    orders = {
        "Volatility -> Magnitude -> Stability": [
            "volatility",
            "magnitude",
            "stability",
        ],
        "Magnitude -> Volatility -> Stability": [
            "magnitude",
            "volatility",
            "stability",
        ],
        "Stability -> Volatility -> Magnitude": [
            "stability",
            "volatility",
            "magnitude",
        ],
    }

    sequential_records = []

    for name, order in orders.items():

        metrics, _, _ = sequential_policy(
            data,
            order,
        )

        metrics["policy"] = name

        sequential_records.append(metrics)
        records.append(metrics)

        print(
            name,
            "| Recall:",
            f"{metrics['recall']:.4f}",
            "| Cost:",
            f"{metrics['average_cost']:.4f}",
        )

    print("\nSTEP 6: Random per-observation sequential policy")

    random_sequential_records = []

    for i in range(RANDOM_SEEDS):

        metrics, _, _ = random_sequential_policy(
            data,
            RANDOM_STATE + i,
        )

        metrics["seed"] = RANDOM_STATE + i

        random_sequential_records.append(metrics)

    random_sequential_df = pd.DataFrame(
        random_sequential_records
    )

    random_sequential_summary = {
        "runs": RANDOM_SEEDS,

        "recall_mean": float(
            random_sequential_df["recall"].mean()
        ),

        "recall_std": float(
            random_sequential_df["recall"].std()
        ),

        "recall_p05": float(
            random_sequential_df["recall"].quantile(0.05)
        ),

        "recall_p95": float(
            random_sequential_df["recall"].quantile(0.95)
        ),

        "average_cost_mean": float(
            random_sequential_df["average_cost"].mean()
        ),

        "average_cost_std": float(
            random_sequential_df["average_cost"].std()
        ),

        "precision_mean": float(
            random_sequential_df["precision"].mean()
        ),

        "fpr_mean": float(
            random_sequential_df["false_positive_rate"].mean()
        ),
    }

    print(
        "Random sequential recall mean:",
        f"{random_sequential_summary['recall_mean']:.4f}",
    )

    print(
        "Random sequential average cost:",
        f"{random_sequential_summary['average_cost_mean']:.4f}",
    )

    print("\nSTEP 7: Budget-aware selective verification")

    budget_records = []

    ranking_policies = {
        "Volatility-ranked": (
            data["volatility_risk_ratio"].to_numpy()
        ),

        "Magnitude-ranked": (
            data["magnitude_risk_ratio"].to_numpy()
        ),

        "Combined-context-ranked": (
            data["combined_context_score"].to_numpy()
        ),

        "Combined-probe-count-ranked": (
            data["combined_probe_signal_score"].to_numpy()
        ),
    }

    for budget in AVERAGE_COST_BUDGETS:

        print(f"\nEvaluating budget: {budget:.2f}")

        for policy_name, ranking in ranking_policies.items():

            metrics, _, _ = selective_full_verification(
                data,
                ranking,
                budget,
            )

            metrics["policy"] = policy_name
            metrics["requested_budget"] = budget

            budget_records.append(metrics)

            print(
                policy_name,
                "| Recall:",
                f"{metrics['recall']:.4f}",
                "| Coverage:",
                f"{metrics['verification_coverage']:.2%}",
            )

        random_runs = []

        for i in range(RANDOM_SEEDS):

            metrics, _, _ = selective_full_verification(
                data,
                None,
                budget,
                seed=RANDOM_STATE + i,
                random_selection=True,
            )

            metrics["seed"] = RANDOM_STATE + i

            random_runs.append(metrics)

        random_budget_df = pd.DataFrame(random_runs)

        random_summary = {
            "policy": "Random full-verification allocation",

            "requested_budget": budget,

            "average_cost": float(
                random_budget_df["average_cost"].mean()
            ),

            "recall_mean": float(
                random_budget_df["recall"].mean()
            ),

            "recall_std": float(
                random_budget_df["recall"].std()
            ),

            "recall_p05": float(
                random_budget_df["recall"].quantile(0.05)
            ),

            "recall_p95": float(
                random_budget_df["recall"].quantile(0.95)
            ),

            "precision_mean": float(
                random_budget_df["precision"].mean()
            ),

            "fpr_mean": float(
                random_budget_df["false_positive_rate"].mean()
            ),

            "verification_coverage": float(
                random_budget_df["verification_coverage"].mean()
            ),
        }

        budget_records.append(random_summary)

        print(
            "Random allocation",
            "| Recall:",
            f"{random_summary['recall_mean']:.4f}",
            "| Coverage:",
            f"{random_summary['verification_coverage']:.2%}",
        )

    budget_df = pd.DataFrame(budget_records)

    print("\nSTEP 8: Saving comparison results")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(records)

    results_df.to_csv(
        RESULTS_PATH,
        index=False,
    )

    budget_df.to_csv(
        BUDGET_RESULTS_PATH,
        index=False,
    )

    sequential_df = pd.DataFrame(
        sequential_records
    )

    sequential_df.to_csv(
        SEQUENTIAL_RESULTS_PATH,
        index=False,
    )

    random_sequential_df.to_csv(
        RANDOM_SEQUENTIAL_PATH,
        index=False,
    )

    summary = {
        "project": "FinTrust",

        "experiment": (
            "Sequential, combined-signal and budget-aware "
            "verification policy comparison"
        ),

        "evaluation_period": (
            "Later temporal validation holdout"
        ),

        "test_set_used": False,

        "holdout_observations": int(len(data)),

        "holdout_failure_rate": float(
            data["material_failure"].mean()
        ),

        "single_and_full_verification": (
            results_df.to_dict(orient="records")
        ),

        "random_sequential_summary": (
            random_sequential_summary
        ),

        "budget_aware_results": (
            budget_df.to_dict(orient="records")
        ),

        "methodology": {
            "sequential": (
                "Execute probes in the specified order and stop "
                "after the first positive signal."
            ),

            "random_sequential": (
                "Randomize the order independently for each "
                "observation and stop after the first positive."
            ),

            "budget_aware": (
                "Fully verify the highest-ranked observations "
                "using all three probes, leaving the rest "
                "unverified."
            ),

            "random_budget": (
                "Randomly select the same number of observations "
                "for full three-probe verification."
            ),

            "cost": (
                "One cost unit per executed probe. These are "
                "simulated costs, not measured runtime."
            ),
        },

        "limitations": [
            (
                "Probe outputs are precomputed, so this experiment "
                "simulates execution and stopping rather than "
                "measuring actual compute savings."
            ),

            (
                "Budget-aware ranking is evaluated on the same "
                "holdout used for comparison. These results are "
                "exploratory and do not establish generalization."
            ),

            (
                "The combined context score uses continuous "
                "volatility and magnitude ratios."
            ),

            (
                "The combined probe score uses the number of "
                "positive signals."
            ),

            (
                "The random sequential policy eventually executes "
                "all probes when earlier probes are negative."
            ),

            (
                "The final test set remains untouched."
            ),
        ],

        "output_files": {
            "main_comparison": str(RESULTS_PATH),
            "budget_comparison": str(BUDGET_RESULTS_PATH),
            "sequential_comparison": str(SEQUENTIAL_RESULTS_PATH),
            "random_sequential_runs": str(RANDOM_SEQUENTIAL_PATH),
        },
    }

    with open(SUMMARY_PATH, "w") as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("FINTRUST VERIFICATION POLICY COMPARISON COMPLETED")
    print("=" * 65)

    print("Main results:", RESULTS_PATH)
    print("Budget results:", BUDGET_RESULTS_PATH)
    print("Sequential results:", SEQUENTIAL_RESULTS_PATH)
    print("Summary:", SUMMARY_PATH)

    print("\nFinal test set was not accessed.")


if __name__ == "__main__":
    main()
