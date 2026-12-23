
from pathlib import Path
import json
import numpy as np
import pandas as pd


# ============================================================
# FINTRUST
# MISS-DECOMPOSITION AND PROBE-SENSITIVITY AUDIT
#
# Diagnostic experiment only.
# No controller tuning.
# No final test access.
# ============================================================


ROOT = Path(__file__).resolve().parents[1]

PROBE_PATH = (
    ROOT / "data" / "processed"
    / "validation_verification_probes.parquet"
)

HOLDOUT_PATH = (
    ROOT / "data" / "processed"
    / "frozen_budget_controller_holdout.parquet"
)

REPORT_DIR = ROOT / "reports" / "day2"
PROCESSED_DIR = ROOT / "data" / "processed"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

KEYS = ["date", "target_date", "symbol"]


# Actual column names in the probe dataset.
PROBE_CANDIDATES = {
    "volatility": ["volatility_probe"],
    "magnitude": ["prediction_magnitude_probe"],
    "stability": ["prediction_stability_probe"],
}


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------

def find_column(df, candidates, description):

    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Could not identify {description}.\n"
        f"Tried: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )


def find_probe_columns(df):

    result = {}

    for probe, candidates in PROBE_CANDIDATES.items():

        result[probe] = find_column(
            df,
            candidates,
            f"{probe} probe column"
        )

    return result


def find_failure_column(df):

    candidates = [
        "material_failure",
        "is_material_failure",
        "failure_label",
        "actual_failure",
    ]

    return find_column(
        df,
        candidates,
        "material failure label"
    )


def find_selection_column(df):

    candidates = [
        "selected_for_verification",
        "controller_flag",
        "selected",
        "verification_selected",
    ]

    return find_column(
        df,
        candidates,
        "controller selection flag"
    )


def as_bool(series, name):

    if series.isna().any():
        raise ValueError(
            f"{name} contains missing values."
        )

    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    values = set(series.unique())

    if values.issubset({0, 1, 0.0, 1.0}):
        return series.astype(bool)

    if values.issubset(
        {"True", "False", "true", "false"}
    ):
        return (
            series.astype(str)
            .str.lower()
            .eq("true")
        )

    raise ValueError(
        f"Unexpected values in {name}: "
        f"{sorted(map(str, values))}"
    )


def safe_rate(numerator, denominator):

    if denominator == 0:
        return None

    return float(numerator / denominator)


def save_json(path, payload):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            payload,
            file,
            indent=2,
            default=str
        )


def get_prediction_magnitude(df):

    if "prediction_magnitude" in df.columns:
        return df["prediction_magnitude"]

    if "random_forest_prediction" in df.columns:
        return df["random_forest_prediction"].abs()

    return None


# ------------------------------------------------------------
# Main audit
# ------------------------------------------------------------

def main():

    print("\nFINTRUST MISS-DECOMPOSITION AUDIT")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load datasets
    # --------------------------------------------------------

    if not PROBE_PATH.exists():
        raise FileNotFoundError(PROBE_PATH)

    if not HOLDOUT_PATH.exists():
        raise FileNotFoundError(HOLDOUT_PATH)

    probes = pd.read_parquet(PROBE_PATH)
    holdout = pd.read_parquet(HOLDOUT_PATH)

    print("\nLoaded datasets:")
    print("Probe rows:", len(probes))
    print("Holdout rows:", len(holdout))

    print("\nProbe columns:")
    print(probes.columns.tolist())

    print("\nHoldout columns:")
    print(holdout.columns.tolist())

    # --------------------------------------------------------
    # 2. Validate required columns
    # --------------------------------------------------------

    for key in KEYS:

        if key not in probes.columns:
            raise ValueError(
                f"Probe dataset missing key: {key}"
            )

        if key not in holdout.columns:
            raise ValueError(
                f"Holdout dataset missing key: {key}"
            )

    if "volatility_20d" not in probes.columns:
        raise ValueError(
            "volatility_20d is missing from probe dataset."
        )

    if probes.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate keys found in probe dataset."
        )

    if holdout.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate keys found in holdout dataset."
        )

    failure_col = find_failure_column(holdout)

    selection_col = find_selection_column(holdout)

    probe_cols = find_probe_columns(probes)

    print("\nIdentified columns:")
    print("Failure label:", failure_col)
    print("Selection flag:", selection_col)
    print("Probe flags:", probe_cols)
    print("Volatility feature: volatility_20d")

    # --------------------------------------------------------
    # 3. Prepare probe data for merge
    # --------------------------------------------------------

    probe_columns_to_merge = (
        KEYS
        + list(probe_cols.values())
        + ["volatility_20d"]
    )

    probe_subset = probes[
        probe_columns_to_merge
    ].copy()

    # Avoid duplicate volatility column names.
    # If holdout has volatility_20d, use the probe version
    # under a separate name for comparison.
    if "volatility_20d" in holdout.columns:

        probe_subset = probe_subset.rename(
            columns={
                "volatility_20d": "probe_volatility_20d"
            }
        )

        volatility_column = "probe_volatility_20d"

    else:

        volatility_column = "volatility_20d"

    # --------------------------------------------------------
    # 4. Merge probe and holdout data
    # --------------------------------------------------------

    data = holdout.merge(
        probe_subset,
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = int(
        (data["_merge"] != "both").sum()
    )

    if unmatched:

        raise ValueError(
            f"{unmatched} holdout observations "
            "have no matching probe records."
        )

    data = data.drop(columns=["_merge"])

    print("\nMerge successful.")
    print("Merged observations:", len(data))

    # --------------------------------------------------------
    # 5. Convert labels and flags
    # --------------------------------------------------------

    data["material_failure"] = as_bool(
        data[failure_col],
        failure_col
    )

    data["selected"] = as_bool(
        data[selection_col],
        selection_col
    )

    for probe, column in probe_cols.items():

        data[f"{probe}_alert"] = as_bool(
            data[column],
            column
        )

    alert_columns = [
        "volatility_alert",
        "magnitude_alert",
        "stability_alert",
    ]

    data["any_probe_alert"] = (
        data[alert_columns].any(axis=1)
    )

    data["alert_count"] = (
        data[alert_columns].sum(axis=1)
    )

    # Precomputed probe flags outside selected observations
    # are not counted as operationally executed alerts.
    data["executed_any_alert"] = (
        data["selected"]
        & data["any_probe_alert"]
    )

    # --------------------------------------------------------
    # 6. Six mutually exclusive outcome categories
    # --------------------------------------------------------

    conditions = [

        data["material_failure"]
        & ~data["selected"],

        data["material_failure"]
        & data["selected"]
        & ~data["any_probe_alert"],

        data["material_failure"]
        & data["selected"]
        & data["any_probe_alert"],

        ~data["material_failure"]
        & ~data["selected"],

        ~data["material_failure"]
        & data["selected"]
        & ~data["any_probe_alert"],

        ~data["material_failure"]
        & data["selected"]
        & data["any_probe_alert"],
    ]

    categories = [
        "MISSED_ALLOCATION",
        "MISSED_VERIFICATION",
        "DETECTED",
        "NOT_SELECTED_NONFAILURE",
        "VERIFIED_NO_ALERT",
        "FALSE_ALERT",
    ]

    data["audit_category"] = np.select(
        conditions,
        categories,
        default="UNCLASSIFIED",
    )

    if (
        data["audit_category"] == "UNCLASSIFIED"
    ).any():

        raise AssertionError(
            "Some observations were not classified."
        )

    category_counts = (
        data["audit_category"]
        .value_counts()
        .rename_axis("category")
        .reset_index(name="observations")
    )

    category_counts["share"] = (
        category_counts["observations"]
        / len(data)
    )

    category_counts.to_csv(
        REPORT_DIR
        / "miss_decomposition_categories.csv",
        index=False
    )

    # --------------------------------------------------------
    # 7. Overall failure decomposition
    # --------------------------------------------------------

    failures = data[
        data["material_failure"]
    ].copy()

    nonfailures = data[
        ~data["material_failure"]
    ].copy()

    total_failures = len(failures)

    allocation_misses = int(
        (~failures["selected"]).sum()
    )

    selected_failures = failures[
        failures["selected"]
    ]

    verification_misses = int(
        (~selected_failures["any_probe_alert"]).sum()
    )

    detected_failures = int(
        selected_failures["any_probe_alert"].sum()
    )

    false_alerts = int(
        (
            nonfailures["selected"]
            & nonfailures["any_probe_alert"]
        ).sum()
    )

    selected_count = int(
        data["selected"].sum()
    )

    summary = {

        "audit": "miss_decomposition_and_probe_sensitivity",

        "purpose": "diagnostic_only",

        "holdout_observations": int(len(data)),

        "unique_symbols": int(
            data["symbol"].nunique()
        ),

        "unique_target_dates": int(
            data["target_date"].nunique()
        ),

        "total_failures": int(total_failures),

        "failure_rate": safe_rate(
            total_failures,
            len(data)
        ),

        "selected_observations": selected_count,

        "selection_rate": safe_rate(
            selected_count,
            len(data)
        ),

        "allocation_misses": allocation_misses,

        "allocation_miss_rate_among_failures": safe_rate(
            allocation_misses,
            total_failures
        ),

        "selected_failures": int(
            len(selected_failures)
        ),

        "verification_misses": verification_misses,

        "verification_miss_rate_among_selected_failures": safe_rate(
            verification_misses,
            len(selected_failures)
        ),

        "detected_failures": detected_failures,

        "probe_detection_rate_among_selected_failures": safe_rate(
            detected_failures,
            len(selected_failures)
        ),

        "overall_failure_recall": safe_rate(
            detected_failures,
            total_failures
        ),

        "false_alerts": false_alerts,

        "precision_among_selected_observations": safe_rate(
            detected_failures,
            detected_failures + false_alerts
        ),

        "final_test_accessed": False,

        "controller_modified": False,
    }

    save_json(
        REPORT_DIR
        / "miss_decomposition_summary.json",
        summary
    )

    # --------------------------------------------------------
    # 8. Individual probe sensitivity
    # --------------------------------------------------------

    probe_rows = []

    for probe in [
        "volatility",
        "magnitude",
        "stability",
    ]:

        alert_col = f"{probe}_alert"

        tp = int(
            (
                data["selected"]
                & data["material_failure"]
                & data[alert_col]
            ).sum()
        )

        fn = int(
            (
                data["selected"]
                & data["material_failure"]
                & ~data[alert_col]
            ).sum()
        )

        fp = int(
            (
                data["selected"]
                & ~data["material_failure"]
                & data[alert_col]
            ).sum()
        )

        tn = int(
            (
                data["selected"]
                & ~data["material_failure"]
                & ~data[alert_col]
            ).sum()
        )

        probe_rows.append({

            "probe": probe,

            "selected_failures": tp + fn,

            "true_positive": tp,

            "false_negative": fn,

            "selected_nonfailures": fp + tn,

            "false_positive": fp,

            "true_negative": tn,

            "sensitivity": safe_rate(
                tp,
                tp + fn
            ),

            "false_positive_rate": safe_rate(
                fp,
                fp + tn
            ),

            "precision": safe_rate(
                tp,
                tp + fp
            ),

            "alert_rate_among_selected": safe_rate(
                tp + fp,
                tp + fp + fn + tn
            ),
        })

    probe_metrics = pd.DataFrame(probe_rows)

    probe_metrics.to_csv(
        REPORT_DIR
        / "selected_probe_sensitivity.csv",
        index=False
    )

    # --------------------------------------------------------
    # 9. Probe combination patterns
    # --------------------------------------------------------

    selected = data[
        data["selected"]
    ].copy()

    selected["probe_pattern"] = (
        "V"
        + selected["volatility_alert"]
        .astype(int).astype(str)

        + "_M"
        + selected["magnitude_alert"]
        .astype(int).astype(str)

        + "_S"
        + selected["stability_alert"]
        .astype(int).astype(str)
    )

    patterns = (
        selected.groupby(
            [
                "probe_pattern",
                "material_failure",
            ],
            dropna=False
        )
        .size()
        .reset_index(name="observations")
    )

    patterns.to_csv(
        REPORT_DIR
        / "selected_probe_combination_patterns.csv",
        index=False
    )

    # --------------------------------------------------------
    # 10. Probe overlap among selected failures
    # --------------------------------------------------------

    selected_failures = selected[
        selected["material_failure"]
    ]

    overlap_definitions = {

        "volatility":
            selected_failures["volatility_alert"],

        "magnitude":
            selected_failures["magnitude_alert"],

        "stability":
            selected_failures["stability_alert"],

        "volatility_and_magnitude":
            (
                selected_failures["volatility_alert"]
                & selected_failures["magnitude_alert"]
            ),

        "volatility_and_stability":
            (
                selected_failures["volatility_alert"]
                & selected_failures["stability_alert"]
            ),

        "magnitude_and_stability":
            (
                selected_failures["magnitude_alert"]
                & selected_failures["stability_alert"]
            ),

        "all_three":
            selected_failures[alert_columns].all(axis=1),

        "none":
            ~selected_failures[alert_columns].any(axis=1),
    }

    overlap_rows = []

    for name, mask in overlap_definitions.items():

        count = int(mask.sum())

        overlap_rows.append({

            "pattern": name,

            "selected_failure_count": count,

            "share_of_selected_failures": safe_rate(
                count,
                len(selected_failures)
            ),
        })

    pd.DataFrame(overlap_rows).to_csv(
        REPORT_DIR
        / "selected_failure_probe_overlap.csv",
        index=False
    )

    # --------------------------------------------------------
    # 11. Volatility regime decomposition
    # --------------------------------------------------------

    data["volatility_quartile"] = pd.qcut(
        data[volatility_column],
        q=4,
        labels=[
            "Low",
            "Medium-low",
            "Medium-high",
            "High",
        ],
        duplicates="drop",
    )

    regime_rows = []

    for regime, group in data.groupby(
        "volatility_quartile",
        observed=True
    ):

        actual_failures = group[
            group["material_failure"]
        ]

        selected_regime_failures = actual_failures[
            actual_failures["selected"]
        ]

        detected = int(
            selected_regime_failures[
                "any_probe_alert"
            ].sum()
        )

        selected_failure_count = len(
            selected_regime_failures
        )

        regime_rows.append({

            "volatility_regime": str(regime),

            "observations": int(len(group)),

            "failures": int(len(actual_failures)),

            "failure_rate": safe_rate(
                len(actual_failures),
                len(group)
            ),

            "selected_observations": int(
                group["selected"].sum()
            ),

            "selection_rate": safe_rate(
                int(group["selected"].sum()),
                len(group)
            ),

            "allocation_misses": int(
                (~actual_failures["selected"]).sum()
            ),

            "selected_failures": selected_failure_count,

            "verification_misses": int(
                (~selected_regime_failures[
                    "any_probe_alert"
                ]).sum()
            ),

            "detected_failures": detected,

            "allocation_recall": safe_rate(
                selected_failure_count,
                len(actual_failures)
            ),

            "conditional_probe_sensitivity": safe_rate(
                detected,
                selected_failure_count
            ),

            "end_to_end_recall": safe_rate(
                detected,
                len(actual_failures)
            ),
        })

    pd.DataFrame(regime_rows).to_csv(
        REPORT_DIR
        / "miss_decomposition_by_volatility.csv",
        index=False
    )

    # --------------------------------------------------------
    # 12. Temporal decomposition
    # --------------------------------------------------------

    dates = np.sort(
        data["target_date"].dropna().unique()
    )

    if len(dates) < 4:
        raise ValueError(
            "Not enough target dates for temporal blocks."
        )

    date_blocks = np.array_split(
        dates,
        4
    )

    temporal_rows = []

    prediction_magnitude = get_prediction_magnitude(
        data
    )

    for block_number, block_dates in enumerate(
        date_blocks,
        start=1
    ):

        group = data[
            data["target_date"].isin(block_dates)
        ]

        actual_failures = group[
            group["material_failure"]
        ]

        selected_block_failures = actual_failures[
            actual_failures["selected"]
        ]

        detected = int(
            selected_block_failures[
                "any_probe_alert"
            ].sum()
        )

        mean_abs_prediction = None

        if prediction_magnitude is not None:

            mean_abs_prediction = float(
                prediction_magnitude.loc[
                    group.index
                ].mean()
            )

        temporal_rows.append({

            "temporal_block": f"B{block_number}",

            "start_date": str(
                pd.Timestamp(block_dates[0]).date()
            ),

            "end_date": str(
                pd.Timestamp(block_dates[-1]).date()
            ),

            "observations": int(len(group)),

            "failures": int(len(actual_failures)),

            "failure_rate": safe_rate(
                len(actual_failures),
                len(group)
            ),

            "selected_rate": safe_rate(
                int(group["selected"].sum()),
                len(group)
            ),

            "allocation_misses": int(
                (~actual_failures["selected"]).sum()
            ),

            "selected_failures": int(
                len(selected_block_failures)
            ),

            "verification_misses": int(
                (
                    ~selected_block_failures[
                        "any_probe_alert"
                    ]
                ).sum()
            ),

            "detected_failures": detected,

            "allocation_recall": safe_rate(
                len(selected_block_failures),
                len(actual_failures)
            ),

            "conditional_probe_sensitivity": safe_rate(
                detected,
                len(selected_block_failures)
            ),

            "end_to_end_recall": safe_rate(
                detected,
                len(actual_failures)
            ),

            "mean_volatility": float(
                group[volatility_column].mean()
            ),

            "mean_abs_prediction": mean_abs_prediction,
        })

    temporal = pd.DataFrame(temporal_rows)

    temporal.to_csv(
        REPORT_DIR
        / "miss_decomposition_by_temporal_block.csv",
        index=False
    )

    # --------------------------------------------------------
    # 13. Block 2 descriptive comparison
    # --------------------------------------------------------

    block2_dates = date_blocks[1]

    block2 = data[
        data["target_date"].isin(block2_dates)
    ]

    other_blocks = data[
        ~data["target_date"].isin(block2_dates)
    ]

    def descriptive_profile(frame, name):

        actual_failures = frame[
            frame["material_failure"]
        ]

        selected_block_failures = actual_failures[
            actual_failures["selected"]
        ]

        magnitude = get_prediction_magnitude(
            frame
        )

        mean_magnitude = (
            float(magnitude.mean())
            if magnitude is not None
            else None
        )

        return {

            "period": name,

            "observations": int(len(frame)),

            "failures": int(len(actual_failures)),

            "failure_rate": safe_rate(
                len(actual_failures),
                len(frame)
            ),

            "mean_volatility": float(
                frame[volatility_column].mean()
            ),

            "median_volatility": float(
                frame[volatility_column].median()
            ),

            "mean_abs_prediction": mean_magnitude,

            "selection_rate": safe_rate(
                int(frame["selected"].sum()),
                len(frame)
            ),

            "selected_failure_count": int(
                len(selected_block_failures)
            ),

            "conditional_probe_sensitivity": safe_rate(
                int(
                    selected_block_failures[
                        "any_probe_alert"
                    ].sum()
                ),
                len(selected_block_failures)
            ),
        }

    block2_profile = pd.DataFrame([

        descriptive_profile(
            block2,
            "Block 2"
        ),

        descriptive_profile(
            other_blocks,
            "Other blocks"
        ),
    ])

    block2_profile.to_csv(
        REPORT_DIR
        / "block2_descriptive_comparison.csv",
        index=False
    )

    # --------------------------------------------------------
    # 14. Corrected symbol-level aggregation
    # --------------------------------------------------------

    data["true_positive"] = (
        data["material_failure"]
        & data["selected"]
        & data["any_probe_alert"]
    )

    data["false_positive"] = (
        ~data["material_failure"]
        & data["selected"]
        & data["any_probe_alert"]
    )

    data["false_negative"] = (
        data["material_failure"]
        & ~(
            data["selected"]
            & data["any_probe_alert"]
        )
    )

    data["true_negative"] = (
        ~data["material_failure"]
        & ~(
            data["selected"]
            & data["any_probe_alert"]
        )
    )

    symbol_rows = []

    for symbol, group in data.groupby("symbol"):

        actual_failures = int(
            group["material_failure"].sum()
        )

        tp = int(
            group["true_positive"].sum()
        )

        fp = int(
            group["false_positive"].sum()
        )

        fn = int(
            group["false_negative"].sum()
        )

        tn = int(
            group["true_negative"].sum()
        )

        symbol_rows.append({

            "symbol": symbol,

            "observations": int(len(group)),

            "actual_failures": actual_failures,

            "true_positives": tp,

            "false_positives": fp,

            "false_negatives": fn,

            "true_negatives": tn,

            "selection_rate": safe_rate(
                int(group["selected"].sum()),
                len(group)
            ),

            "failure_recall": safe_rate(
                tp,
                actual_failures
            ),
        })

    symbol_table = pd.DataFrame(symbol_rows)

    symbol_table = symbol_table[
        symbol_table["observations"] >= 20
    ].copy()

    symbol_table.sort_values(
        ["false_negatives", "actual_failures"],
        ascending=False,
        inplace=True
    )

    symbol_table.to_csv(
        REPORT_DIR
        / "corrected_symbol_outcome_aggregation.csv",
        index=False
    )

    # --------------------------------------------------------
    # 15. Consistency checks
    # --------------------------------------------------------

    assert (
        allocation_misses
        + verification_misses
        + detected_failures
        == total_failures
    ), "Failure decomposition does not reconcile."

    assert (
        int(data["true_positive"].sum())
        == detected_failures
    )

    assert (
        int(data["false_positive"].sum())
        == false_alerts
    )

    assert (
        int(data["false_negative"].sum())
        == allocation_misses + verification_misses
    )

    assert (
        int(data["true_negative"].sum())
        + int(data["false_positive"].sum())
        + int(data["false_negative"].sum())
        + int(data["true_positive"].sum())
        == len(data)
    ), "Confusion matrix does not reconcile."

    # --------------------------------------------------------
    # 16. Save row-level diagnostic dataset
    # --------------------------------------------------------

    output_columns = KEYS + [

        "material_failure",

        "selected",

        *alert_columns,

        "alert_count",

        "any_probe_alert",

        "audit_category",

        volatility_column,
    ]

    if "prediction_magnitude" in data.columns:

        output_columns.append(
            "prediction_magnitude"
        )

    elif "random_forest_prediction" in data.columns:

        output_columns.append(
            "random_forest_prediction"
        )

    data[output_columns].to_parquet(
        PROCESSED_DIR
        / "miss_decomposition_holdout.parquet",
        index=False
    )

    # --------------------------------------------------------
    # 17. Final output
    # --------------------------------------------------------

    print("\nAUDIT COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nFAILURE DECOMPOSITION")

    print("Total failures:", total_failures)

    print("Allocation misses:", allocation_misses)

    print("Verification misses:", verification_misses)

    print("Detected failures:", detected_failures)

    print("\nKEY RATES")

    print(
        "Allocation miss rate:",
        summary[
            "allocation_miss_rate_among_failures"
        ]
    )

    print(
        "Conditional probe sensitivity:",
        summary[
            "probe_detection_rate_among_selected_failures"
        ]
    )

    print(
        "End-to-end failure recall:",
        summary[
            "overall_failure_recall"
        ]
    )

    print("\nINDIVIDUAL PROBE SENSITIVITY")

    print(
        probe_metrics.to_string(index=False)
    )

    print("\nTEMPORAL DECOMPOSITION")

    print(
        temporal.to_string(index=False)
    )

    print("\nBLOCK 2 COMPARISON")

    print(
        block2_profile.to_string(index=False)
    )

    print("\nREPORTS SAVED TO:")

    print(REPORT_DIR)

    print("\nFinal test accessed: NO")

    print("Controller modified: NO")

    print("\nAll consistency checks passed.")


if __name__ == "__main__":
    main()
