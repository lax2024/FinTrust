
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

HOLDOUT_PATH = (
    ROOT / "data" / "processed"
    / "frozen_budget_controller_holdout.parquet"
)

PROBES_PATH = (
    ROOT / "data" / "processed"
    / "validation_verification_probes.parquet"
)

REPORT_DIR = ROOT / "reports" / "day2"

TEMPORAL_PATH = (
    REPORT_DIR / "robustness_temporal_results.csv"
)

REGIME_PATH = (
    REPORT_DIR / "robustness_volatility_regimes.csv"
)

POLICY_PATH = (
    REPORT_DIR / "robustness_policy_comparison.csv"
)

CONCENTRATION_PATH = (
    REPORT_DIR / "robustness_symbol_concentration.csv"
)

SUMMARY_PATH = (
    REPORT_DIR / "frozen_controller_robustness_summary.json"
)

MERGE_KEYS = ["date", "target_date", "symbol"]

PROBE_COLUMNS = [
    "volatility_probe",
    "prediction_magnitude_probe",
    "prediction_stability_probe",
]

RANDOM_SEEDS = 1000
RANDOM_STATE = 42
VERIFICATION_COVERAGE = 1 / 3


def calculate_metrics(labels, decisions):

    actual = np.asarray(labels).astype(bool)
    predicted = np.asarray(decisions).astype(bool)

    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())

    return {
        "observations": int(len(actual)),
        "failures": int(actual.sum()),
        "detected_failures": tp,
        "false_positives": fp,
        "missed_failures": fn,
        "precision": (
            tp / (tp + fp) if tp + fp else 0.0
        ),
        "recall": (
            tp / (tp + fn) if tp + fn else 0.0
        ),
        "false_positive_rate": (
            fp / (fp + tn) if fp + tn else 0.0
        ),
        "flagged": int(predicted.sum()),
    }


def build_policy_decisions(data, ranking_column):

    n = len(data)

    number_selected = int(
        np.floor(VERIFICATION_COVERAGE * n)
    )

    scores = data[ranking_column].to_numpy(dtype=float)

    if not np.isfinite(scores).all():
        raise ValueError(
            f"Invalid ranking scores in {ranking_column}"
        )

    selected_indices = np.argpartition(
        scores,
        -number_selected,
    )[-number_selected:]

    selected = np.zeros(n, dtype=bool)
    selected[selected_indices] = True

    probe_signals = np.column_stack([
        data[column].to_numpy().astype(bool)
        for column in PROBE_COLUMNS
    ])

    decisions = np.zeros(n, dtype=bool)

    decisions[selected] = (
        probe_signals[selected].any(axis=1)
    )

    return selected, decisions


def evaluate_temporal_blocks(data, decisions):

    unique_dates = np.array(
        sorted(data["target_date"].unique())
    )

    date_blocks = np.array_split(unique_dates, 4)

    records = []

    for block_number, dates in enumerate(date_blocks, start=1):

        mask = data["target_date"].isin(dates).to_numpy()

        metrics = calculate_metrics(
            data.loc[mask, "material_failure"],
            decisions[mask],
        )

        metrics["period"] = f"Block {block_number}"
        metrics["start_date"] = str(pd.Timestamp(dates[0]).date())
        metrics["end_date"] = str(pd.Timestamp(dates[-1]).date())

        records.append(metrics)

    # Also report monthly performance.
    monthly = data["target_date"].dt.to_period("M")

    for month in sorted(monthly.unique()):

        mask = (monthly == month).to_numpy()

        metrics = calculate_metrics(
            data.loc[mask, "material_failure"],
            decisions[mask],
        )

        metrics["period"] = str(month)
        metrics["start_date"] = str(month.start_time.date())
        metrics["end_date"] = str(month.end_time.date())

        records.append(metrics)

    return pd.DataFrame(records)


def evaluate_volatility_regimes(data, decisions):

    result = data[
        ["material_failure", "volatility_risk_score"]
    ].copy()

    result["decision"] = decisions

    result["volatility_regime"] = pd.qcut(
        result["volatility_risk_score"].rank(method="first"),
        q=4,
        labels=["Low", "Medium-low", "Medium-high", "High"],
    )

    records = []

    for regime, group in result.groupby(
        "volatility_regime",
        observed=True,
    ):

        metrics = calculate_metrics(
            group["material_failure"],
            group["decision"],
        )

        metrics["volatility_regime"] = str(regime)

        records.append(metrics)

    return pd.DataFrame(records)


def evaluate_symbol_concentration(data, selected):

    selected_data = data.loc[
        selected,
        ["symbol", "material_failure"],
    ].copy()

    grouped = (
        selected_data
        .groupby("symbol")
        .agg(
            selected_observations=("symbol", "size"),
            selected_failures=("material_failure", "sum"),
        )
        .sort_values(
            "selected_observations",
            ascending=False,
        )
    )

    grouped["share_of_selected"] = (
        grouped["selected_observations"]
        / len(selected_data)
    )

    grouped["failure_rate"] = (
        grouped["selected_failures"]
        / grouped["selected_observations"]
    )

    grouped = grouped.reset_index()

    top_10_share = float(
        grouped.head(10)["selected_observations"].sum()
        / len(selected_data)
    )

    top_20_share = float(
        grouped.head(20)["selected_observations"].sum()
        / len(selected_data)
    )

    return grouped, top_10_share, top_20_share


def bootstrap_recall_difference(
    data,
    context_decisions,
    volatility_decisions,
):

    dates = np.array(
        sorted(data["target_date"].unique())
    )

    date_indices = {
        date: np.flatnonzero(
            data["target_date"].to_numpy() == date
        )
        for date in dates
    }

    rng = np.random.default_rng(RANDOM_STATE)

    differences = []

    for _ in range(RANDOM_SEEDS):

        sampled_dates = rng.choice(
            dates,
            size=len(dates),
            replace=True,
        )

        sampled_indices = np.concatenate([
            date_indices[date]
            for date in sampled_dates
        ])

        labels = data["material_failure"].to_numpy()[
            sampled_indices
        ].astype(bool)

        context = context_decisions[sampled_indices]
        volatility = volatility_decisions[sampled_indices]

        total_failures = int(labels.sum())

        if total_failures == 0:
            continue

        context_recall = (
            int((labels & context).sum())
            / total_failures
        )

        volatility_recall = (
            int((labels & volatility).sum())
            / total_failures
        )

        differences.append(
            context_recall - volatility_recall
        )

    differences = np.asarray(differences)

    return {
        "bootstrap_runs": int(len(differences)),
        "mean_recall_difference": float(differences.mean()),
        "confidence_interval_95": [
            float(np.quantile(differences, 0.025)),
            float(np.quantile(differences, 0.975)),
        ],
        "probability_context_beats_volatility": float(
            np.mean(differences > 0)
        ),
    }


def main():

    print("\n" + "=" * 65)
    print("FINTRUST FROZEN CONTROLLER ROBUSTNESS AUDIT")
    print("=" * 65)

    if not HOLDOUT_PATH.exists():
        raise FileNotFoundError(HOLDOUT_PATH)

    if not PROBES_PATH.exists():
        raise FileNotFoundError(PROBES_PATH)

    print("\nSTEP 1: Loading frozen holdout and probe data")

    holdout = pd.read_parquet(HOLDOUT_PATH)
    probes = pd.read_parquet(PROBES_PATH)

    for column in ["date", "target_date"]:
        holdout[column] = pd.to_datetime(holdout[column])
        probes[column] = pd.to_datetime(probes[column])

    holdout["symbol"] = holdout["symbol"].astype(str)
    probes["symbol"] = probes["symbol"].astype(str)

    if holdout.duplicated(MERGE_KEYS).any():
        raise ValueError("Duplicate holdout keys.")

    if probes.duplicated(MERGE_KEYS).any():
        raise ValueError("Duplicate probe keys.")

    required_holdout = (
        MERGE_KEYS
        + [
            "material_failure",
            "context_risk_score",
            "volatility_risk_score",
            "magnitude_risk_score",
        ]
    )

    required_probes = MERGE_KEYS + PROBE_COLUMNS

    for column in required_holdout:
        if column not in holdout.columns:
            raise ValueError(
                f"Missing holdout column: {column}"
            )

    for column in required_probes:
        if column not in probes.columns:
            raise ValueError(
                f"Missing probe column: {column}"
            )

    data = holdout.merge(
        probes[MERGE_KEYS + PROBE_COLUMNS],
        on=MERGE_KEYS,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (data["_merge"] == "both").all():
        raise ValueError(
            "Some holdout observations could not be matched "
            "to their verification probes."
        )

    data = data.drop(columns=["_merge"])

    if data[PROBE_COLUMNS].isna().any().any():
        raise ValueError("Missing verification probe outputs.")

    data = data.sort_values(
        ["target_date", "symbol"]
    ).reset_index(drop=True)

    print("Holdout observations:", f"{len(data):,}")
    print("Unique symbols:", f"{data['symbol'].nunique():,}")
    print("Unique target dates:", f"{data['target_date'].nunique():,}")

    print("\nSTEP 2: Reconstructing frozen ranking policies")

    context_selected, context_decisions = (
        build_policy_decisions(
            data,
            "context_risk_score",
        )
    )

    volatility_selected, volatility_decisions = (
        build_policy_decisions(
            data,
            "volatility_risk_score",
        )
    )

    magnitude_selected, magnitude_decisions = (
        build_policy_decisions(
            data,
            "magnitude_risk_score",
        )
    )

    policy_records = []

    policies = {
        "Frozen logistic context model": (
            context_selected,
            context_decisions,
        ),
        "Volatility only": (
            volatility_selected,
            volatility_decisions,
        ),
        "Magnitude only": (
            magnitude_selected,
            magnitude_decisions,
        ),
    }

    for policy, (selected, decisions) in policies.items():

        metrics = calculate_metrics(
            data["material_failure"],
            decisions,
        )

        metrics["policy"] = policy
        metrics["verification_coverage"] = float(
            selected.mean()
        )
        metrics["average_cost"] = float(
            3 * selected.mean()
        )

        policy_records.append(metrics)

        print(
            policy,
            "| Recall:",
            f"{metrics['recall']:.4f}",
            "| Precision:",
            f"{metrics['precision']:.4f}",
        )

    policy_df = pd.DataFrame(policy_records)

    print("\nSTEP 3: Temporal robustness")

    temporal_df = evaluate_temporal_blocks(
        data,
        context_decisions,
    )

    block_df = temporal_df[
        temporal_df["period"].str.startswith("Block")
    ]

    print(
        block_df[
            ["period", "start_date", "end_date", "recall", "precision"]
        ].to_string(index=False)
    )

    print("\nSTEP 4: Volatility regime robustness")

    regime_df = evaluate_volatility_regimes(
        data,
        context_decisions,
    )

    print(
        regime_df[
            [
                "volatility_regime",
                "observations",
                "failures",
                "recall",
                "precision",
            ]
        ].to_string(index=False)
    )

    print("\nSTEP 5: Stock concentration audit")

    concentration_df, top_10_share, top_20_share = (
        evaluate_symbol_concentration(
            data,
            context_selected,
        )
    )

    print("Top 10 symbol share:", f"{top_10_share:.2%}")
    print("Top 20 symbol share:", f"{top_20_share:.2%}")

    print("\nSTEP 6: Statistical comparison")

    bootstrap_result = bootstrap_recall_difference(
        data,
        context_decisions,
        volatility_decisions,
    )

    print(
        "Mean recall difference (context - volatility):",
        f"{bootstrap_result['mean_recall_difference']:.4f}",
    )

    print(
        "95% bootstrap interval:",
        bootstrap_result["confidence_interval_95"],
    )

    print(
        "Bootstrap probability context beats volatility:",
        f"{bootstrap_result['probability_context_beats_volatility']:.2%}",
    )

    print("\nSTEP 7: Saving audit results")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporal_df.to_csv(
        TEMPORAL_PATH,
        index=False,
    )

    regime_df.to_csv(
        REGIME_PATH,
        index=False,
    )

    policy_df.to_csv(
        POLICY_PATH,
        index=False,
    )

    concentration_df.to_csv(
        CONCENTRATION_PATH,
        index=False,
    )

    summary = {
        "project": "FinTrust",
        "experiment": "Frozen controller robustness audit",
        "test_set_used": False,
        "holdout_observations": int(len(data)),
        "holdout_start": str(data["target_date"].min().date()),
        "holdout_end": str(data["target_date"].max().date()),
        "verification_coverage": VERIFICATION_COVERAGE,
        "average_cost": 3 * VERIFICATION_COVERAGE,
        "policy_comparison": policy_records,
        "temporal_block_results": (
            block_df.to_dict(orient="records")
        ),
        "volatility_regime_results": (
            regime_df.to_dict(orient="records")
        ),
        "symbol_concentration": {
            "top_10_share": top_10_share,
            "top_20_share": top_20_share,
        },
        "bootstrap_comparison": bootstrap_result,
        "limitations": [
            "The holdout has been used in earlier exploratory work.",
            "This audit does not constitute independent final testing.",
            "Bootstrap resampling uses target dates as clusters.",
            "Results are conditional on the existing failure labels.",
            "Verification costs remain simulated rather than measured.",
            "The volatility-only comparison is an internal ranking baseline.",
        ],
        "output_files": {
            "temporal": str(TEMPORAL_PATH),
            "volatility_regimes": str(REGIME_PATH),
            "policy_comparison": str(POLICY_PATH),
            "symbol_concentration": str(CONCENTRATION_PATH),
        },
    }

    with open(SUMMARY_PATH, "w") as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("ROBUSTNESS AUDIT COMPLETED")
    print("=" * 65)

    print("Summary:", SUMMARY_PATH)
    print("Temporal results:", TEMPORAL_PATH)
    print("Regime results:", REGIME_PATH)
    print("Policy results:", POLICY_PATH)
    print("Concentration results:", CONCENTRATION_PATH)

    print("\nNo controller tuning was performed.")
    print("No final test data was accessed.")


if __name__ == "__main__":
    main()
