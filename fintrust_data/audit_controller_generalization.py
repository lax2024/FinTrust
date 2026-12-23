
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

REPORT_DIR = ROOT / "reports" / "day2"
OUTPUT_DIR = ROOT / "data" / "processed"

REPORT_PATH = (
    REPORT_DIR / "controller_generalization_audit.json"
)

PROBE_RESULTS_PATH = (
    REPORT_DIR / "individual_probe_performance.csv"
)

RANDOM_RESULTS_PATH = (
    REPORT_DIR / "random_baseline_repeated_results.csv"
)

HOLDOUT_PATH = (
    OUTPUT_DIR / "validation_temporal_holdout_results.parquet"
)

DEVELOPMENT_FRACTION = 0.60
RANDOM_SEEDS = 100
RANDOM_STATE = 42

MAX_AVERAGE_COST = 2.40
MAX_FPR = 0.10

VOLATILITY_WEIGHTS = [0.25, 0.50, 0.75]

LOW_THRESHOLDS = [
    0.50, 0.75, 1.00, 1.25, 1.50
]

HIGH_THRESHOLDS = [
    1.25, 1.50, 1.75, 2.00, 2.50, 3.00, 4.00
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
    }


def add_risk_features(data, volatility_threshold, magnitude_threshold):

    data = data.copy()

    data["volatility_risk_ratio"] = (
        data["volatility_20d"].abs()
        / volatility_threshold
    )

    data["magnitude_risk_ratio"] = (
        data["random_forest_prediction"].abs()
        / magnitude_threshold
    )

    return data


def evaluate_policy(
    data,
    volatility_weight,
    low_threshold,
    high_threshold,
    stability_threshold,
):

    magnitude_weight = 1.0 - volatility_weight

    score = (
        volatility_weight
        * data["volatility_risk_ratio"].to_numpy()
        + magnitude_weight
        * data["magnitude_risk_ratio"].to_numpy()
    )

    high_risk = score >= high_threshold

    medium_risk = (
        (score >= low_threshold)
        & (score < high_threshold)
    )

    stability_signal = (
        data["prediction_stability_change"].to_numpy()
        > stability_threshold
    )

    decisions = (
        high_risk
        | (medium_risk & stability_signal)
    )

    total_cost = (
        2 * len(data)
        + int(medium_risk.sum())
    )

    average_cost = total_cost / len(data)

    metrics = calculate_metrics(
        data["material_failure"],
        decisions,
    )

    metrics.update({
        "volatility_weight": float(volatility_weight),
        "magnitude_weight": float(magnitude_weight),
        "low_threshold": float(low_threshold),
        "high_threshold": float(high_threshold),
        "stability_executions": int(medium_risk.sum()),
        "total_probe_cost": int(total_cost),
        "average_cost": float(average_cost),
        "cost_per_detected_failure": (
            total_cost / metrics["true_positives"]
            if metrics["true_positives"] > 0
            else None
        ),
    })

    return metrics, decisions, medium_risk, score


def search_policy(
    development,
    stability_threshold,
):

    candidates = []

    for weight in VOLATILITY_WEIGHTS:

        for low in LOW_THRESHOLDS:

            for high in HIGH_THRESHOLDS:

                if high <= low:
                    continue

                metrics, _, _, _ = evaluate_policy(
                    development,
                    weight,
                    low,
                    high,
                    stability_threshold,
                )

                candidates.append(metrics)

    candidate_df = pd.DataFrame(candidates)

    eligible = candidate_df[
        candidate_df["average_cost"] <= MAX_AVERAGE_COST
    ].copy()

    constrained = eligible[
        eligible["false_positive_rate"] <= MAX_FPR
    ]

    if not constrained.empty:

        selected = constrained.sort_values(
            by=[
                "recall",
                "precision",
                "average_cost",
            ],
            ascending=[False, False, True],
        ).iloc[0]

        selection_method = (
            "Maximum recall under cost and FPR constraints"
        )

    elif not eligible.empty:

        selected = eligible.sort_values(
            by=[
                "recall",
                "precision",
                "average_cost",
            ],
            ascending=[False, False, True],
        ).iloc[0]

        selection_method = (
            "Maximum recall under cost constraint; "
            "no policy met FPR constraint"
        )

    else:

        raise ValueError(
            "No candidate policy fits the cost constraint."
        )

    return selected.to_dict(), candidate_df, selection_method


def random_matched_budget(
    data,
    total_cost,
    seed,
):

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

    return decisions


def evaluate_individual_probes(data):

    probe_columns = {
        "volatility": "volatility_probe",
        "prediction_magnitude": "prediction_magnitude_probe",
        "prediction_stability": "prediction_stability_probe",
    }

    results = []

    for name, column in probe_columns.items():

        metrics = calculate_metrics(
            data["material_failure"],
            data[column],
        )

        metrics["probe"] = name

        results.append(metrics)

    return pd.DataFrame(results)


def main():

    print("\nSTEP 1: Loading validation data")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    if not PROBE_REPORT_PATH.exists():
        raise FileNotFoundError(PROBE_REPORT_PATH)

    data = pd.read_parquet(INPUT_PATH)

    with open(PROBE_REPORT_PATH, "r") as file:
        probe_report = json.load(file)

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

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if data.empty:
        raise ValueError("Input dataset is empty.")

    if data["material_failure"].isna().any():
        raise ValueError("Missing failure labels.")

    if data.duplicated(
        ["date", "target_date", "symbol"]
    ).any():
        raise ValueError("Duplicate observations detected.")

    data["date"] = pd.to_datetime(data["date"])
    data["target_date"] = pd.to_datetime(data["target_date"])

    print("Total validation observations:", f"{len(data):,}")

    print("\nSTEP 2: Loading training-calibrated thresholds")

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
        raise ValueError("Invalid calibration threshold.")

    data = add_risk_features(
        data,
        volatility_threshold,
        magnitude_threshold,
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

    print("\nSTEP 3: Creating chronological development and holdout periods")

    # Split by unique target dates, not individual rows.
    # All observations for one target date stay together.

    target_dates = np.array(
        sorted(data["target_date"].dropna().unique())
    )

    split_index = int(
        len(target_dates) * DEVELOPMENT_FRACTION
    )

    if split_index <= 0 or split_index >= len(target_dates):
        raise ValueError("Invalid temporal split.")

    development_dates = set(target_dates[:split_index])
    holdout_dates = set(target_dates[split_index:])

    development = data[
        data["target_date"].isin(development_dates)
    ].copy()

    holdout = data[
        data["target_date"].isin(holdout_dates)
    ].copy()

    if development.empty or holdout.empty:
        raise ValueError("Development or holdout set is empty.")

    print("Development observations:", f"{len(development):,}")
    print("Holdout observations:", f"{len(holdout):,}")

    print(
        "Development target-date range:",
        development["target_date"].min().date(),
        "to",
        development["target_date"].max().date(),
    )

    print(
        "Holdout target-date range:",
        holdout["target_date"].min().date(),
        "to",
        holdout["target_date"].max().date(),
    )

    print("\nSTEP 4: Selecting controller using development period only")

    selected, candidate_df, selection_method = search_policy(
        development,
        stability_threshold,
    )

    print("Configurations evaluated:", len(candidate_df))

    print("Selection method:", selection_method)

    print(
        "Selected volatility weight:",
        selected["volatility_weight"],
    )

    print(
        "Selected magnitude weight:",
        selected["magnitude_weight"],
    )

    print(
        "Selected low threshold:",
        selected["low_threshold"],
    )

    print(
        "Selected high threshold:",
        selected["high_threshold"],
    )

    print("\nSTEP 5: Evaluating frozen controller on later holdout")

    adaptive_metrics, adaptive_decisions, medium_risk, risk_score = (
        evaluate_policy(
            holdout,
            selected["volatility_weight"],
            selected["low_threshold"],
            selected["high_threshold"],
            stability_threshold,
        )
    )

    print(
        "Holdout recall:",
        f"{adaptive_metrics['recall']:.4f}",
    )

    print(
        "Holdout precision:",
        f"{adaptive_metrics['precision']:.4f}",
    )

    print(
        "Holdout FPR:",
        f"{adaptive_metrics['false_positive_rate']:.4f}",
    )

    print(
        "Holdout average cost:",
        f"{adaptive_metrics['average_cost']:.4f}",
    )

    print("\nSTEP 6: Repeating random matched-budget baseline")

    random_records = []

    for i in range(RANDOM_SEEDS):

        seed = RANDOM_STATE + i

        random_decisions = random_matched_budget(
            holdout,
            adaptive_metrics["total_probe_cost"],
            seed,
        )

        metrics = calculate_metrics(
            holdout["material_failure"],
            random_decisions,
        )

        metrics["seed"] = seed

        metrics["average_cost"] = (
            adaptive_metrics["total_probe_cost"]
            / len(holdout)
        )

        random_records.append(metrics)

    random_df = pd.DataFrame(random_records)

    random_recall = random_df["recall"]
    random_precision = random_df["precision"]
    random_fpr = random_df["false_positive_rate"]

    random_summary = {
        "number_of_runs": RANDOM_SEEDS,

        "recall_mean": float(random_recall.mean()),
        "recall_std": float(random_recall.std()),
        "recall_p05": float(random_recall.quantile(0.05)),
        "recall_median": float(random_recall.median()),
        "recall_p95": float(random_recall.quantile(0.95)),

        "precision_mean": float(random_precision.mean()),
        "precision_std": float(random_precision.std()),

        "fpr_mean": float(random_fpr.mean()),
        "fpr_std": float(random_fpr.std()),

        "fraction_of_runs_beaten_by_adaptive_recall": float(
            (random_recall < adaptive_metrics["recall"]).mean()
        ),
    }

    print(
        "Random recall mean:",
        f"{random_summary['recall_mean']:.4f}",
    )

    print(
        "Random recall standard deviation:",
        f"{random_summary['recall_std']:.4f}",
    )

    print(
        "Random recall 5th–95th percentile:",
        f"{random_summary['recall_p05']:.4f}",
        "to",
        f"{random_summary['recall_p95']:.4f}",
    )

    print(
        "Adaptive recall:",
        f"{adaptive_metrics['recall']:.4f}",
    )

    print(
        "Random runs beaten by adaptive:",
        f"{random_summary['fraction_of_runs_beaten_by_adaptive_recall']:.2%}",
    )

    print("\nSTEP 7: Evaluating individual probes on holdout")

    probe_results = evaluate_individual_probes(holdout)

    for _, row in probe_results.iterrows():

        print(
            row["probe"],
            "| Recall:",
            f"{row['recall']:.4f}",
            "| Precision:",
            f"{row['precision']:.4f}",
            "| FPR:",
            f"{row['false_positive_rate']:.4f}",
        )

    print("\nSTEP 8: Saving results")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    random_df.to_csv(
        RANDOM_RESULTS_PATH,
        index=False,
    )

    probe_results.to_csv(
        PROBE_RESULTS_PATH,
        index=False,
    )

    holdout_output = holdout[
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

    holdout_output["context_risk_score"] = risk_score

    holdout_output["stability_verification_executed"] = (
        medium_risk.astype("int8")
    )

    holdout_output["controller_flag"] = (
        adaptive_decisions.astype("int8")
    )

    holdout_output["verification_cost"] = (
        2 + medium_risk.astype("int8")
    )

    holdout_output["controller_decision"] = np.select(
        [
            adaptive_decisions,
            medium_risk,
        ],
        [
            "ESCALATE",
            "VERIFY_MEDIUM_RISK",
        ],
        default="STOP_LOW_RISK",
    )

    holdout_output.to_parquet(
        HOLDOUT_PATH,
        index=False,
    )

    summary = {
        "project": "FinTrust",

        "experiment": (
            "Temporal holdout controller generalization "
            "and repeated random baseline audit"
        ),

        "test_set_used": False,

        "split": {
            "development_fraction": DEVELOPMENT_FRACTION,
            "development_observations": int(len(development)),
            "holdout_observations": int(len(holdout)),
            "development_start": str(
                development["target_date"].min().date()
            ),
            "development_end": str(
                development["target_date"].max().date()
            ),
            "holdout_start": str(
                holdout["target_date"].min().date()
            ),
            "holdout_end": str(
                holdout["target_date"].max().date()
            ),
        },

        "selection_method": selection_method,

        "selected_policy": selected,

        "adaptive_holdout_metrics": adaptive_metrics,

        "random_matched_budget_summary": random_summary,

        "individual_probe_results": (
            probe_results.to_dict(orient="records")
        ),

        "limitations": [
            (
                "The controller is selected on the earlier "
                "validation period and evaluated on the later "
                "validation period."
            ),
            (
                "The holdout is an internal temporal validation "
                "period, not the untouched final test set."
            ),
            (
                "Random baseline results use random probe "
                "execution allocation across observations."
            ),
            (
                "One unit of cost is assigned to each probe. "
                "Actual runtime and resource cost are not measured."
            ),
            (
                "Probe thresholds were calibrated using training "
                "data, but the probe signals are precomputed."
            ),
            (
                "The validation dataset has already been used in "
                "earlier experiments, so this is not a pristine "
                "independent research test."
            ),
        ],

        "output_files": {
            "report": str(REPORT_PATH),
            "random_runs": str(RANDOM_RESULTS_PATH),
            "individual_probes": str(PROBE_RESULTS_PATH),
            "holdout_decisions": str(HOLDOUT_PATH),
        },
    }

    with open(REPORT_PATH, "w") as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 60)
    print("FINTRUST GENERALIZATION AUDIT COMPLETED")
    print("=" * 60)

    print("Report:", REPORT_PATH)
    print("Random results:", RANDOM_RESULTS_PATH)
    print("Probe results:", PROBE_RESULTS_PATH)
    print("Holdout decisions:", HOLDOUT_PATH)

    print("\nThe final test set was not accessed.")


if __name__ == "__main__":
    main()
