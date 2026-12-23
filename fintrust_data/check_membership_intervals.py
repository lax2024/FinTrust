
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "tejhq"


def main():
    df = pd.read_parquet(
        RAW / "universe" / "nse_liquid.parquet"
    )

    df["rebalance_date"] = pd.to_datetime(df["rebalance_date"])
    df["valid_to"] = pd.to_datetime(df["valid_to"])

    dates = sorted(df["rebalance_date"].unique())

    print("\nMEMBERSHIP INTERVAL INVESTIGATION")
    print("=" * 70)

    # Inspect selected consecutive snapshots.
    selected_dates = [
        pd.Timestamp("2010-05-03"),
        pd.Timestamp("2010-06-01"),
        pd.Timestamp("2011-06-01"),
        pd.Timestamp("2011-10-03"),
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-02-01")
    ]

    for date in selected_dates:
        rows = df[df["rebalance_date"] == date]

        if rows.empty:
            continue

        next_dates = [d for d in dates if d > date]
        next_date = next_dates[0] if next_dates else None

        print(f"\nSnapshot: {date.date()}")
        print("Members:", rows["symbol"].nunique())
        print("Valid-to minimum:", rows["valid_to"].min())
        print("Valid-to maximum:", rows["valid_to"].max())
        print("Next snapshot:", next_date)

        if next_date is not None:
            print(
                "Days from snapshot to next snapshot:",
                (next_date - date).days
            )

        print(
            "Valid-to equals next snapshot:",
            int((rows["valid_to"] == next_date).sum())
            if next_date is not None else "N/A"
        )

        print(
            "Valid-to before next snapshot:",
            int((rows["valid_to"] < next_date).sum())
            if next_date is not None else "N/A"
        )

        print(
            "Valid-to after next snapshot:",
            int((rows["valid_to"] > next_date).sum())
            if next_date is not None else "N/A"
        )

        print("\nExample membership records:")
        print(
            rows[["symbol", "rank", "rebalance_date", "valid_to"]]
            .head(5)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
