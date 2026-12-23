
from pathlib import Path
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PANEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nse_eq_top500_2010_2025.parquet"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "day1"
REPORT_PATH = REPORT_DIR / "identity_period_sensitivity.json"


def main():
    print("\nSTEP 1: Loading integrated research panel")

    if not PANEL_PATH.exists():
        raise FileNotFoundError(
            f"Panel not found: {PANEL_PATH}"
        )

    df = pd.read_parquet(PANEL_PATH)

    required_columns = [
        "date",
        "symbol",
        "identity_status",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year

    print(f"Loaded observations: {len(df):,}")

    print("\nSTEP 2: Checking identity status categories")

    print("\nOverall identity status:")
    overall = (
        df["identity_status"]
        .value_counts(dropna=False)
        .sort_index()
    )

    for status, count in overall.items():
        percentage = count / len(df) * 100
        print(
            f"{status}: {count:,} "
            f"({percentage:.3f}%)"
        )

    print("\nSTEP 3: Comparing early and later periods")

    df["period"] = df["year"].apply(
        lambda year: (
            "2010-2011"
            if year <= 2011
            else "2012-2025"
        )
    )

    period_summary = (
        df.groupby(["period", "identity_status"])
        .size()
        .unstack(fill_value=0)
    )

    period_summary["total_rows"] = (
        period_summary.sum(axis=1)
    )

    status_columns = [
        col for col in period_summary.columns
        if col != "total_rows"
    ]

    for col in status_columns:
        period_summary[f"{col}_pct"] = (
            period_summary[col]
            / period_summary["total_rows"]
            * 100
        )

    print("\nPeriod comparison:")
    print(period_summary.to_string())

    print("\nSTEP 4: Annual identity-status audit")

    annual_summary = (
        df.groupby(["year", "identity_status"])
        .size()
        .unstack(fill_value=0)
    )

    annual_summary["total_rows"] = (
        annual_summary.sum(axis=1)
    )

    for col in status_columns:
        if col in annual_summary.columns:
            annual_summary[f"{col}_pct"] = (
                annual_summary[col]
                / annual_summary["total_rows"]
                * 100
            )

    print("\nAnnual summary:")
    print(annual_summary.to_string())

    print("\nSTEP 5: Checking period totals")

    total_rows = len(df)
    period_total = period_summary["total_rows"].sum()

    if total_rows != period_total:
        raise AssertionError(
            "Period totals do not match panel rows."
        )

    status_total = overall.sum()

    if total_rows != status_total:
        raise AssertionError(
            "Identity status totals do not match panel rows."
        )

    print("Total panel rows:", f"{total_rows:,}")
    print("Period totals match:", total_rows == period_total)
    print("Status totals match:", total_rows == status_total)

    print("\nSTEP 6: Saving audit report")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "panel": str(PANEL_PATH),
        "period_comparison": (
            period_summary.reset_index().to_dict(
                orient="records"
            )
        ),
        "annual_summary": (
            annual_summary.reset_index().to_dict(
                orient="records"
            )
        ),
        "total_rows": int(total_rows),
        "period_totals_match": bool(
            total_rows == period_total
        ),
        "status_totals_match": bool(
            total_rows == status_total
        ),
    }

    with open(REPORT_PATH, "w") as file:
        json.dump(report, file, indent=4, default=str)

    print("\n" + "=" * 55)
    print("IDENTITY PERIOD SENSITIVITY AUDIT COMPLETED")
    print("=" * 55)

    print("Report saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
