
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

BLOCK_PATH = REPORT_DIR / "failure_investigation_temporal.csv"
ERROR_PATH = REPORT_DIR / "failure_investigation_error_types.csv"
REGIME_PATH = REPORT_DIR / "failure_investigation_regimes.csv"
MAGNITUDE_PATH = REPORT_DIR / "failure_investigation_magnitude.csv"
SYMBOL_PATH = REPORT_DIR / "failure_investigation_symbols.csv"
SUMMARY_PATH = REPORT_DIR / "failure_investigation_summary.json"

KEYS = ["date", "target_date", "symbol"]

PROBES = [
    "volatility_probe",
    "prediction_magnitude_probe",
    "prediction_stability_probe",
]

RANDOM_STATE = 42


def calculate_metrics(group):

    actual = group["material_failure"].astype(bool)
    predicted = group["controller_flag"].astype(bool)

    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())

    return {
        "observations": int(len(group)),
        "actual_failures": int(actual.sum()),
        "detected_failures": tp,
        "missed_failures": fn,
        "false_positives": fp,
        "true_negatives": tn,
        "failure_rate": float(actual.mean()),
        "precision": (
            tp / (tp + fp) if tp + fp else 0.0
        ),
        "recall": (
            tp / (tp + fn) if tp + fn else 0.0
        ),
        "false_positive_rate": (
            fp / (fp + tn) if fp + tn else 0.0
        ),
        "selection_rate": float(
            group["selected_for_verification"].mean()
        ),
        "average_verification_cost": float(
            group["verification_cost"].mean()
        ),
    }


def grouped_analysis(data, column):

    records = []

    for name, group in data.groupby(
        column,
        observed=True,
        dropna=False,
    ):

        result = calculate_metrics(group)
        result[column] = str(name)
        records.append(result)

    return pd.DataFrame(records)


def assign_temporal_blocks(data):

    dates = np.array(
        sorted(data["target_date"].unique())
    )

    blocks = np.array_split(dates, 4)

    date_to_block = {}

    for i, block_dates in enumerate(blocks, start=1):
        for date in block_dates:
            date_to_block[date] = f"Block {i}"

    data = data.copy()

    data["temporal_block"] = (
        data["target_date"].map(date_to_block)
    )

    return data


def assign_quartiles(data, source_column, output_column):

    data = data.copy()

    if data[source_column].isna().any():
        raise ValueError(
            f"Missing values in {source_column}"
        )

    data[output_column] = pd.qcut(
        data[source_column].rank(method="first"),
        q=4,
        labels=[
            "Low",
            "Medium-low",
            "Medium-high",
            "High",
        ],
    )

    return data


def main():

    print("\n" + "=" * 68)
    print("FINTRUST FAILURE INVESTIGATION")
    print("=" * 68)

    if not HOLDOUT_PATH.exists():
        raise FileNotFoundError(HOLDOUT_PATH)

    if not PROBES_PATH.exists():
        raise FileNotFoundError(PROBES_PATH)

    print("\nSTEP 1: Loading frozen controller decisions")

    holdout = pd.read_parquet(HOLDOUT_PATH)
    probes = pd.read_parquet(PROBES_PATH)

    for frame in [holdout, probes]:
        for column in ["date", "target_date"]:
            frame[column] = pd.to_datetime(frame[column])

        frame["symbol"] = frame["symbol"].astype(str)

    if holdout.duplicated(KEYS).any():
        raise ValueError("Duplicate holdout keys.")

    if probes.duplicated(KEYS).any():
        raise ValueError("Duplicate probe keys.")

    required_holdout = (
        KEYS
        + [
            "material_failure",
            "context_risk_score",
            "volatility_risk_score",
            "magnitude_risk_score",
            "selected_for_verification",
            "verification_cost",
            "controller_flag",
        ]
    )

    for column in required_holdout:
        if column not in holdout.columns:
            raise ValueError(
                f"Missing holdout column: {column}"
            )

    for column in PROBES:
        if column not in probes.columns:
            raise ValueError(
                f"Missing probe column: {column}"
            )

    # Bring in probe outputs and any additional useful features
    # without duplicating existing holdout columns.
    additional_columns = [
        column
        for column in probes.columns
        if column in PROBES
        or (
            column not in holdout.columns
            and column not in KEYS
        )
    ]

    data = holdout.merge(
        probes[KEYS + additional_columns],
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = int((data["_merge"] != "both").sum())

    if unmatched:
        raise ValueError(
            f"{unmatched} holdout observations lack probe records."
        )

    data = data.drop(columns=["_merge"])

    if data[PROBES].isna().any().any():
        raise ValueError("Missing probe results.")

    data = data.sort_values(
        ["target_date", "symbol"]
    ).reset_index(drop=True)

    for column in [
        "material_failure",
        "selected_for_verification",
        "controller_flag",
    ]:
        data[column] = data[column].astype(bool)

    print("Observations:", f"{len(data):,}")
    print("Symbols:", f"{data['symbol'].nunique():,}")

    print("\nSTEP 2: Reconstructing outcome categories")

    data["outcome_category"] = np.select(
        [
            data["material_failure"]
            & data["controller_flag"],

            data["material_failure"]
            & ~data["controller_flag"],

            ~data["material_failure"]
            & data["controller_flag"],
        ],
        [
            "True positive",
            "False negative",
            "False positive",
        ],
        default="True negative",
    )

    print(
        data["outcome_category"]
        .value_counts()
        .to_string()
    )

    print("\nSTEP 3: Investigating temporal performance")

    data = assign_temporal_blocks(data)

    temporal_records = []

    for block, group in data.groupby(
        "temporal_block",
        sort=True,
    ):

        result = calculate_metrics(group)

        result["period"] = block
        result["start_date"] = str(
            group["target_date"].min().date()
        )
        result["end_date"] = str(
            group["target_date"].max().date()
        )

        temporal_records.append(result)

    temporal_df = pd.DataFrame(temporal_records)

    print(
        temporal_df[
            [
                "period",
                "start_date",
                "end_date",
                "observations",
                "actual_failures",
                "detected_failures",
                "missed_failures",
                "recall",
                "precision",
            ]
        ].to_string(index=False)
    )

    print("\nSTEP 4: Investigating volatility regimes")

    data = assign_quartiles(
        data,
        "volatility_risk_score",
        "volatility_regime",
    )

    regime_df = grouped_analysis(
        data,
        "volatility_regime",
    )

    print(
        regime_df[
            [
                "volatility_regime",
                "observations",
                "actual_failures",
                "detected_failures",
                "missed_failures",
                "recall",
                "selection_rate",
            ]
        ].to_string(index=False)
    )

    print("\nSTEP 5: Investigating prediction magnitude")

    data = assign_quartiles(
        data,
        "magnitude_risk_score",
        "magnitude_regime",
    )

    magnitude_df = grouped_analysis(
        data,
        "magnitude_regime",
    )

    print(
        magnitude_df[
            [
                "magnitude_regime",
                "observations",
                "actual_failures",
                "missed_failures",
                "recall",
                "selection_rate",
            ]
        ].to_string(index=False)
    )

    print("\nSTEP 6: Investigating false positives and missed failures")

    error_records = []

    for category in [
        "True positive",
        "False negative",
        "False positive",
        "True negative",
    ]:

        group = data[
            data["outcome_category"] == category
        ]

        if group.empty:
            continue

        record = {
            "outcome_category": category,
            "observations": int(len(group)),
            "share_of_holdout": float(
                len(group) / len(data)
            ),
            "mean_context_score": float(
                group["context_risk_score"].mean()
            ),
            "mean_volatility_score": float(
                group["volatility_risk_score"].mean()
            ),
            "mean_magnitude_score": float(
                group["magnitude_risk_score"].mean()
            ),
        }

        for probe in PROBES:
            record[f"{probe}_rate"] = float(
                group[probe].astype(bool).mean()
            )

        error_records.append(record)

    error_df = pd.DataFrame(error_records)

    print(error_df.to_string(index=False))

    print("\nSTEP 7: Investigating stock concentration")

    symbol_df = (
        data.groupby("symbol")
        .agg(
            observations=("symbol", "size"),
            failures=("material_failure", "sum"),
            detected_failures=("controller_flag", "sum"),
            selected=("selected_for_verification", "sum"),
        )
        .reset_index()
    )

    symbol_df["failure_rate"] = (
        symbol_df["failures"]
        / symbol_df["observations"]
    )

    symbol_df["selection_rate"] = (
        symbol_df["selected"]
        / symbol_df["observations"]
    )

    symbol_df["missed_failures"] = (
        symbol_df["failures"]
        - symbol_df["detected_failures"]
    )

    symbol_df = symbol_df.sort_values(
        ["missed_failures", "failures"],
        ascending=False,
    )

    print(
        symbol_df.head(15).to_string(index=False)
    )

    print("\nSTEP 8: Analysing missed failures by period")

    missed = data[
        data["outcome_category"] == "False negative"
    ].copy()

    missed_by_block = (
        missed.groupby("temporal_block")
        .size()
        .rename("missed_failures")
        .reset_index()
    )

    missed_by_regime = (
        missed.groupby("volatility_regime", observed=True)
        .size()
        .rename("missed_failures")
        .reset_index()
    )

    print("Missed failures by temporal block:")
    print(missed_by_block.to_string(index=False))

    print("\nMissed failures by volatility regime:")
    print(missed_by_regime.to_string(index=False))

    print("\nSTEP 9: Saving investigation reports")

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporal_df.to_csv(
        BLOCK_PATH,
        index=False,
    )

    error_df.to_csv(
        ERROR_PATH,
        index=False,
    )

    regime_df.to_csv(
        REGIME_PATH,
        index=False,
    )

    magnitude_df.to_csv(
        MAGNITUDE_PATH,
        index=False,
    )

    symbol_df.to_csv(
        SYMBOL_PATH,
        index=False,
    )

    summary = {
        "project": "FinTrust",
        "experiment": "Failure investigation and error characterisation",
        "test_set_used": False,
        "observations": int(len(data)),
        "symbols": int(data["symbol"].nunique()),
        "target_dates": int(data["target_date"].nunique()),
        "outcome_counts": {
            str(key): int(value)
            for key, value in (
                data["outcome_category"]
                .value_counts()
                .items()
            )
        },
        "temporal_results": (
            temporal_df.to_dict(orient="records")
        ),
        "volatility_regime_results": (
            regime_df.to_dict(orient="records")
        ),
        "magnitude_regime_results": (
            magnitude_df.to_dict(orient="records")
        ),
        "error_characteristics": (
            error_df.to_dict(orient="records")
        ),
        "missed_failure_count": int(len(missed)),
        "missed_failures_by_block": (
            missed_by_block.to_dict(orient="records")
        ),
        "missed_failures_by_volatility": (
            missed_by_regime.to_dict(orient="records")
        ),
        "methodology_notes": [
            "The existing frozen controller decisions are reused.",
            "No model fitting or controller tuning is performed.",
            "Failure labels are used only for retrospective analysis.",
            "Stock-level counts are descriptive, not permanent risk scores.",
            "The final independent test dataset is not accessed.",
        ],
        "output_files": {
            "temporal": str(BLOCK_PATH),
            "error_types": str(ERROR_PATH),
            "volatility": str(REGIME_PATH),
            "magnitude": str(MAGNITUDE_PATH),
            "symbols": str(SYMBOL_PATH),
        },
    }

    with open(SUMMARY_PATH, "w") as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 68)
    print("FINTRUST FAILURE INVESTIGATION COMPLETED")
    print("=" * 68)

    print("Temporal report:", BLOCK_PATH)
    print("Error report:", ERROR_PATH)
    print("Regime report:", REGIME_PATH)
    print("Magnitude report:", MAGNITUDE_PATH)
    print("Symbol report:", SYMBOL_PATH)
    print("Summary:", SUMMARY_PATH)

    print("\nNo controller tuning was performed.")
    print("No final test data was accessed.")


if __name__ == "__main__":
    main()
