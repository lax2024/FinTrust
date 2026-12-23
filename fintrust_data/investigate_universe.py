
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "tejhq"


def main():
    universe = pd.read_parquet(
        RAW / "universe" / "nse_liquid.parquet"
    )

    history = pd.read_parquet(
        RAW / "symbol_history" / "nse.parquet"
    )

    prices = pd.read_parquet(
        RAW / "nse" / "year=2025" / "nse_2025.parquet",
        columns=["symbol"]
    )

    universe_symbols = set(universe["symbol"].dropna())
    history_symbols = set(history["symbol"].dropna())
    price_symbols = set(prices["symbol"].dropna())

    missing = sorted(universe_symbols - history_symbols)

    print("\nMISSING SYMBOLS")
    print("=" * 55)
    print("Count:", len(missing))

    print("\nSymbol | In 2025 prices? | Universe records")

    for symbol in missing:
        in_prices = symbol in price_symbols
        count = int((universe["symbol"] == symbol).sum())

        print(
            f"{symbol} | {in_prices} | {count}"
        )

    # Inspect the largest gaps between rebalance dates.
    dates = sorted(
        pd.to_datetime(
            universe["rebalance_date"]
        ).dropna().unique()
    )

    gaps = pd.Series(dates).diff().dt.days

    print("\nLARGEST REBALANCE GAPS")
    print("=" * 55)

    gap_table = pd.DataFrame({
        "previous_date": dates[:-1],
        "next_date": dates[1:],
        "gap_days": gaps.iloc[1:].values
    })

    print(
        gap_table.sort_values(
            "gap_days", ascending=False
        ).head(10).to_string(index=False)
    )

    # Check whether membership validity is consistent
    universe["rebalance_date"] = pd.to_datetime(
        universe["rebalance_date"]
    )
    universe["valid_to"] = pd.to_datetime(
        universe["valid_to"]
    )

    universe["validity_days"] = (
        universe["valid_to"] - universe["rebalance_date"]
    ).dt.days

    print("\nMEMBERSHIP VALIDITY COUNTS")
    print(
        universe["validity_days"]
        .value_counts()
        .sort_index()
        .to_string()
    )


if __name__ == "__main__":
    main()
