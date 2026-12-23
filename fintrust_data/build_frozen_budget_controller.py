

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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

MODEL_RESULTS_PATH = (
    REPORT_DIR / "frozen_budget_controller_results.csv"
)

RANDOM_RESULTS_PATH = (
    REPORT_DIR / "frozen_budget_random_runs.csv"
)

SUMMARY_PATH = (
    REPORT_DIR / "frozen_budget_controller_summary.json"
)

HOLDOUT_OUTPUT_PATH = (
    ROOT / "data" / "processed"
    / "frozen_budget_controller_holdout.parquet"
)

DEVELOPMENT_FRACTION = 0.60

RANDOM_SEEDS = 100
RANDOM_STATE = 42

AVERAGE_COST_BUDGETS = [
    0.50, 0.75, 1.00, 1.25, 1.50,
    1.75, 2.00, 2.25, 2.50, 2.75, 3.00
]

# Pre-verification context features.
FEATURES = [
    "volatility_20d",
    "prediction_magnitude",
]

LABEL_COLUMN = "material_failure"

PROBE_COLUMNS = [
    "volatility_probe",
    "prediction_magnitude_probe",
    "prediction_stability_probe",
]

MERGE_KEYS = [
    "date",
    "target_date",
    "symbol",
]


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

    metrics["average_cost"] = float(
        total_cost / n
    )

    metrics["cost_per_detected_failure"] = (
        float(total_cost / metrics["true_positives"])
        if metrics["true_positives"] > 0
        else None
    )

    return metrics


def select_top_observations(scores, number_selected):

    n = len(scores)

    if number_selected <= 0:
        return np.array([], dtype=int)

    if number_selected >= n:
        return np.arange(n)

    scores = np.asarray(scores, dtype=float)

    if not np.isfinite(scores).all():
        raise ValueError(
            "Ranking scores contain missing or infinite values."
        )

    return np.argpartition(
        scores,
        -number_selected,
    )[-number_selected:]


def evaluate_allocation(
    data,
    ranking_scores,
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

        selected_indices = select_top_observations(
            ranking_scores,
            number_selected,
        )

    selected_mask = np.zeros(n, dtype=bool)
    selected_mask[selected_indices] = True

    # All three probes are executed only on selected observations.
    probe_signals = np.column_stack([
        data[column].to_numpy().astype(bool)
        for column in PROBE_COLUMNS
    ])

    decisions = np.zeros(n, dtype=bool)

    if number_selected > 0:

        decisions[selected_mask] = (
            probe_signals[selected_mask].any(axis=1)
        )

    total_cost = 3 * number_selected

    metrics = calculate_metrics(
        data[LABEL_COLUMN],
        decisions,
    )

    add_cost_metrics(
        metrics,
        total_cost,
        n,
    )

    metrics["requested_average_cost"] = float(
        average_cost_budget
    )

    metrics["observations_verified"] = int(
        number_selected
    )

    metrics["verification_coverage"] = float(
        selected_mask.mean()
    )

    return metrics, decisions, selected_mask


def summarize_random_runs(random_df):

    return {
        "runs": int(len(random_df)),

        "recall_mean": float(
            random_df["recall"].mean()
        ),

        "recall_std": float(
            random_df["recall"].std()
        ),

        "recall_p05": float(
            random_df["recall"].quantile(0.05)
        ),

        "recall_median": float(
            random_df["recall"].median()
        ),

        "recall_p95": float(
            random_df["recall"].quantile(0.95)
        ),

        "precision_mean": float(
            random_df["precision"].mean()
        ),

        "fpr_mean": float(
            random_df["false_positive_rate"].mean()
        ),

        "average_cost_mean": float(
            random_df["average_cost"].mean()
        ),

        "verification_coverage_mean": float(
            random_df["verification_coverage"].mean()
        ),
    }


def main():

    print("\nSTEP 1: Loading validation data")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    if not PROBE_REPORT_PATH.exists():
        raise FileNotFoundError(PROBE_REPORT_PATH)

    data = pd.read_parquet(INPUT_PATH)

    with open(PROBE_REPORT_PATH, "r") as file:
        probe_report = json.load(file)

    # FIX: Derive prediction magnitude from the original prediction.
    if "random_forest_prediction" not in data.columns:
        raise ValueError(
            "Missing random_forest_prediction column. "
            "Cannot calculate prediction magnitude."
        )

    data["prediction_magnitude"] = (
        data["random_forest_prediction"].abs()
    )

    required_columns = (
        MERGE_KEYS
        + [LABEL_COLUMN]
        + FEATURES
        + PROBE_COLUMNS
    )

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print(
        "Prediction magnitude successfully derived."
    )

    print(
        "Magnitude missing values:",
        int(data["prediction_magnitude"].isna().sum()),
    )

    for column in ["date", "target_date"]:
        data[column] = pd.to_datetime(
            data[column],
            errors="raise",
        )

    data["symbol"] = data["symbol"].astype(str)

    if data.duplicated(MERGE_KEYS).any():
        raise ValueError(
            "Duplicate date/target_date/symbol observations."
        )

    if data[LABEL_COLUMN].isna().any():
        raise ValueError(
            "Failure labels contain missing values."
        )

    if data[PROBE_COLUMNS].isna().any().any():
        raise ValueError(
            "Probe outputs contain missing values."
        )

    if not set(data[LABEL_COLUMN].unique()).issubset(
        {0, 1, False, True}
    ):
        raise ValueError(
            "Failure labels must be binary."
        )

    print(
        "Total validation observations:",
        f"{len(data):,}",
    )

    print("\nSTEP 2: Creating chronological development and holdout")

    # All observations sharing a target date remain together.
    target_dates = np.array(
        sorted(data["target_date"].unique())
    )

    split_index = int(
        len(target_dates) * DEVELOPMENT_FRACTION
    )

    if split_index <= 0 or split_index >= len(target_dates):
        raise ValueError(
            "Invalid chronological split."
        )

    development_dates = set(
        target_dates[:split_index]
    )

    holdout_dates = set(
        target_dates[split_index:]
    )

    development = data[
        data["target_date"].isin(development_dates)
    ].copy()

    holdout = data[
        data["target_date"].isin(holdout_dates)
    ].copy()

    if development.empty or holdout.empty:
        raise ValueError(
            "Development or holdout period is empty."
        )

    if (
        development["target_date"].max()
        >= holdout["target_date"].min()
    ):
        raise ValueError(
            "Temporal split overlap detected."
        )

    print(
        "Development observations:",
        f"{len(development):,}",
    )

    print(
        "Holdout observations:",
        f"{len(holdout):,}",
    )

    print(
        "Development period:",
        development["target_date"].min().date(),
        "to",
        development["target_date"].max().date(),
    )

    print(
        "Holdout period:",
        holdout["target_date"].min().date(),
        "to",
        holdout["target_date"].max().date(),
    )

    print("\nSTEP 3: Training frozen context-risk model")

    X_development = development[FEATURES].copy()
    y_development = development[LABEL_COLUMN].astype(int)

    if y_development.nunique() != 2:
        raise ValueError(
            "Development data must contain both failure classes."
        )

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    model.fit(
        X_development,
        y_development,
    )

    # Model is frozen from this point.
    # It is not refitted using holdout labels.

    print("Model training completed.")
    print("Features:", FEATURES)
    print(
        "Training observations:",
        f"{len(development):,}",
    )

    print("\nSTEP 4: Generating holdout risk rankings")

    X_holdout = holdout[FEATURES].copy()

    context_risk_scores = model.predict_proba(
        X_holdout
    )[:, 1]

    if not np.isfinite(context_risk_scores).all():
        raise ValueError(
            "Model produced invalid risk scores."
        )

    holdout = holdout.copy()

    holdout["context_risk_score"] = (
        context_risk_scores
    )

    holdout["volatility_risk_score"] = (
        holdout["volatility_20d"].abs()
    )

    holdout["magnitude_risk_score"] = (
        holdout["prediction_magnitude"].abs()
    )

    ranking_policies = {
        "Frozen logistic context model": (
            holdout["context_risk_score"].to_numpy()
        ),

        "Volatility only": (
            holdout["volatility_risk_score"].to_numpy()
        ),

        "Magnitude only": (
            holdout["magnitude_risk_score"].to_numpy()
        ),
    }

    print(
        "Risk scores generated for:",
        f"{len(holdout):,}",
        "holdout observations.",
    )

    print("\nSTEP 5: Evaluating frozen ranking at multiple budgets")

    policy_records = []
    random_records = []
    selected_masks = {}

    for budget in AVERAGE_COST_BUDGETS:

        print(
            f"\nAverage cost budget: {budget:.2f}"
        )

        for policy_name, ranking_scores in ranking_policies.items():

            metrics, decisions, selected_mask = (
                evaluate_allocation(
                    holdout,
                    ranking_scores,
                    budget,
                )
            )

            metrics["policy"] = policy_name

            policy_records.append(metrics)

            if budget == 1.00:
                selected_masks[policy_name] = (
                    selected_mask
                )

            print(
                policy_name,
                "| Recall:",
                f"{metrics['recall']:.4f}",
                "| Precision:",
                f"{metrics['precision']:.4f}",
                "| FPR:",
                f"{metrics['false_positive_rate']:.4f}",
                "| Coverage:",
                f"{metrics['verification_coverage']:.2%}",
            )

        # Random full verification at the same budget.
        for i in range(RANDOM_SEEDS):

            metrics, _, _ = evaluate_allocation(
                holdout,
                None,
                budget,
                seed=RANDOM_STATE + i,
                random_selection=True,
            )

            metrics["seed"] = RANDOM_STATE + i
            metrics["requested_average_cost"] = budget

            random_records.append(metrics)

        current_random = pd.DataFrame([
            row for row in random_records
            if row["requested_average_cost"] == budget
        ])

        random_summary = summarize_random_runs(
            current_random
        )

        print(
            "Random mean recall:",
            f"{random_summary['recall_mean']:.4f}",
        )

        print(
            "Random recall 5th-95th percentile:",
            f"{random_summary['recall_p05']:.4f}",
            "to",
            f"{random_summary['recall_p95']:.4f}",
        )

    print("\nSTEP 6: Evaluating individual verification signals")

    individual_probe_results = []

    for column in PROBE_COLUMNS:

        decisions = holdout[column].to_numpy().astype(bool)

        metrics = calculate_metrics(
            holdout[LABEL_COLUMN],
            decisions,
        )

        metrics["probe"] = column

        individual_probe_results.append(metrics)

        print(
            column,
            "| Recall:",
            f"{metrics['recall']:.4f}",
            "| Precision:",
            f"{metrics['precision']:.4f}",
            "| FPR:",
            f"{metrics['false_positive_rate']:.4f}",
        )

    print("\nSTEP 7: Saving results")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(policy_records)
    random_df = pd.DataFrame(random_records)

    results_df.to_csv(
        MODEL_RESULTS_PATH,
        index=False,
    )

    random_df.to_csv(
        RANDOM_RESULTS_PATH,
        index=False,
    )

    probe_results_df = pd.DataFrame(
        individual_probe_results
    )

    probe_results_df.to_csv(
        REPORT_DIR / "frozen_controller_individual_probes.csv",
        index=False,
    )

    # Save primary model decisions at average cost 1.00.
    primary_policy = "Frozen logistic context model"

    primary_mask = selected_masks[primary_policy]

    primary_output = holdout[
        MERGE_KEYS + [
            LABEL_COLUMN,
            "context_risk_score",
            "volatility_risk_score",
            "magnitude_risk_score",
        ]
    ].copy()

    primary_output["selected_for_verification"] = (
        primary_mask.astype("int8")
    )

    primary_output["verification_cost"] = (
        3 * primary_mask.astype("int8")
    )

    primary_probe_flags = np.column_stack([
        holdout[column].to_numpy().astype(bool)
        for column in PROBE_COLUMNS
    ])

    primary_decisions = np.zeros(
        len(holdout),
        dtype=bool,
    )

    primary_decisions[primary_mask] = (
        primary_probe_flags[primary_mask].any(axis=1)
    )

    primary_output["controller_flag"] = (
        primary_decisions.astype("int8")
    )

    primary_output["controller_decision"] = np.where(
        primary_mask,
        np.where(
            primary_decisions,
            "ESCALATE",
            "VERIFIED_NO_ALERT",
        ),
        "NOT_SELECTED",
    )

    primary_output.to_parquet(
        HOLDOUT_OUTPUT_PATH,
        index=False,
    )

    random_summaries = {}

    for budget in AVERAGE_COST_BUDGETS:

        subset = random_df[
            random_df["requested_average_cost"] == budget
        ]

        random_summaries[str(budget)] = (
            summarize_random_runs(subset)
        )

    summary = {
        "project": "FinTrust",

        "experiment": (
            "Frozen pre-verification context-risk ranking "
            "with budget-aware verification"
        ),

        "test_set_used": False,

        "split": {
            "development_fraction": DEVELOPMENT_FRACTION,

            "development_observations": int(
                len(development)
            ),

            "holdout_observations": int(
                len(holdout)
            ),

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

        "ranking_model": {
            "type": "LogisticRegression",

            "features": FEATURES,

            "class_weight": "balanced",

            "random_state": RANDOM_STATE,

            "trained_on_development_only": True,

            "refitted_on_holdout": False,

            "probe_outputs_used_for_ranking": False,
        },

        "policy_results": (
            results_df.to_dict(orient="records")
        ),

        "random_baseline_results": random_summaries,

        "individual_probe_results": (
            individual_probe_results
        ),

        "methodology": {
            "allocation": (
                "Select the highest-ranked observations, "
                "then execute all three verification probes "
                "on selected observations."
            ),

            "random_baseline": (
                "Randomly select the same number of observations "
                "for full three-probe verification."
            ),

            "cost": (
                "Three units per selected observation. "
                "Unselected observations have zero verification cost."
            ),

            "ranking": (
                "The logistic model is trained on earlier "
                "development labels and frozen before holdout scoring."
            ),

            "prediction_magnitude": (
                "Absolute value of random_forest_prediction."
            ),
        },

        "limitations": [
            (
                "This is an internal temporal validation experiment, "
                "not the final independent test."
            ),

            (
                "The validation dataset has already been used "
                "in earlier exploratory experiments."
            ),

            (
                "Volatility and prediction magnitude are treated "
                "as pre-verification context variables."
            ),

            (
                "The three verification signals are precomputed. "
                "Actual runtime and resource costs are not measured."
            ),

            (
                "The logistic model uses a small feature set and "
                "fixed hyperparameters."
            ),

            (
                "The ranking model is not trained using probe "
                "outputs, preventing circular probe-count ranking."
            ),
        ],

        "output_files": {
            "policy_results": str(MODEL_RESULTS_PATH),

            "random_runs": str(RANDOM_RESULTS_PATH),

            "individual_probes": str(
                REPORT_DIR / "frozen_controller_individual_probes.csv"
            ),

            "holdout_decisions": str(HOLDOUT_OUTPUT_PATH),
        },
    }

    with open(SUMMARY_PATH, "w") as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("FINTRUST FROZEN BUDGET CONTROLLER COMPLETED")
    print("=" * 65)

    print("Policy results:", MODEL_RESULTS_PATH)
    print("Random results:", RANDOM_RESULTS_PATH)
    print("Summary:", SUMMARY_PATH)
    print("Holdout decisions:", HOLDOUT_OUTPUT_PATH)

    print("\nRanking model was trained on development data only.")
    print("Probe outputs were not used for risk ranking.")
    print("Final test set was not accessed.")


if __name__ == "__main__":
    main()
