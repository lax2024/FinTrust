
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "tejhq"
REPORTS = ROOT / "reports" / "day1"


def main():
    universe = pd.read_parquet(
        RAW / "universe" / "nse_liquid.parquet"
    )

    history = pd.read_parquet(
        RAW / "symbol_history" / "nse.parquet"
    )

    universe_symbols = set(universe["symbol"].dropna())
    history_symbols = set(history["symbol"].dropna())

    missing = sorted(universe_symbols - history_symbols)

    results = []

    print("\nHISTORICAL SYMBOL COVERAGE")
    print("=" * 75)

    for symbol in missing:
        years_found = []
        rows_per_year = {}

        for year in range(2010, 2026):
            path = (
                RAW / "nse" / f"year={year}"
                / f"nse_{year}.parquet"
            )

            df = pd.read_parquet(
                path, columns=["symbol"]
            )

            count = int((df["symbol"] == symbol).sum())

            if count:
                years_found.append(year)
                rows_per_year[str(year)] = count

        universe_rows = universe[
            universe["symbol"] == symbol
        ]

        record = {
            "symbol": symbol,
            "universe_records": len(universe_rows),
            "first_universe_date": str(
                universe_rows["rebalance_date"].min()
            ),
            "last_universe_date": str(
                universe_rows["rebalance_date"].max()
            ),
            "price_years_found": years_found,
            "price_rows_by_year": rows_per_year
        }

        results.append(record)

        print(f"\n{symbol}")
        print("Universe records:", record["universe_records"])
        print("Universe dates:",
              record["first_universe_date"],
              "to", record["last_universe_date"])
        print("Price years:", years_found)
        print("Price rows:", rows_per_year)

    REPORTS.mkdir(parents=True, exist_ok=True)

    output = REPORTS / "missing_symbol_coverage.json"

    pd.Series(results).to_json(
        output,
        orient="values",
        indent=2
    )

    print("\nSaved report:", output)


if __name__ == "__main__":
    main()
