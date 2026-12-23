
from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "tejhq"
REPORTS = ROOT / "reports" / "day1"


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)

    results = {}

    # 1. Historical liquid universe
    universe_path = RAW / "universe" / "nse_liquid.parquet"
    universe = pd.read_parquet(universe_path)

    universe["rebalance_date"] = pd.to_datetime(
        universe["rebalance_date"], errors="coerce"
    )
    universe["valid_to"] = pd.to_datetime(
        universe["valid_to"], errors="coerce"
    )

    results["universe"] = {
        "rows": len(universe),
        "unique_symbols": int(universe["symbol"].nunique()),
        "unique_rebalance_dates": int(
            universe["rebalance_date"].nunique()
        ),
        "date_min": str(universe["rebalance_date"].min()),
        "date_max": str(universe["rebalance_date"].max()),
        "duplicate_date_rank_symbol": int(
            universe.duplicated(
                ["rebalance_date", "rank", "symbol"]
            ).sum()
        ),
        "duplicate_date_symbol": int(
            universe.duplicated(
                ["rebalance_date", "symbol"]
            ).sum()
        ),
        "invalid_ranks": int(
            (universe["rank"] <= 0).sum()
        ),
        "invalid_turnover": int(
            (universe["avg_turnover_63d"] < 0).sum()
        ),
        "missing_values": {
            col: int(universe[col].isna().sum())
            for col in [
                "rebalance_date", "symbol", "rank",
                "valid_to", "avg_turnover_63d"
            ]
        }
    }

    members_per_date = universe.groupby(
        "rebalance_date"
    )["symbol"].nunique()

    results["universe"]["members_per_rebalance"] = {
        "min": int(members_per_date.min()),
        "median": float(members_per_date.median()),
        "max": int(members_per_date.max())
    }

    # 2. Symbol history
    history_path = RAW / "symbol_history" / "nse.parquet"
    history = pd.read_parquet(history_path)

    history["valid_from"] = pd.to_datetime(
        history["valid_from"], errors="coerce"
    )
    history["valid_to"] = pd.to_datetime(
        history["valid_to"], errors="coerce"
    )

    results["symbol_history"] = {
        "rows": len(history),
        "unique_symbols": int(history["symbol"].nunique()),
        "unique_isins": int(history["isin"].nunique()),
        "missing_valid_from": int(history["valid_from"].isna().sum()),
        "invalid_intervals": int(
            (
                history["valid_to"].notna()
                & (history["valid_to"] < history["valid_from"])
            ).sum()
        ),
        "duplicate_symbol_intervals": int(
            history.duplicated(
                ["symbol", "valid_from", "valid_to"]
            ).sum()
        )
    }

    # 3. Corporate actions
    action_results = {}

    for year in range(2021, 2026):
        path = RAW / "actions" / f"nse_{year}.parquet"
        actions = pd.read_parquet(path)

        actions["ex_date"] = pd.to_datetime(
            actions["ex_date"], errors="coerce"
        )

        action_results[str(year)] = {
            "rows": len(actions),
            "unique_symbols": int(actions["symbol"].nunique()),
            "missing_ex_date": int(actions["ex_date"].isna().sum()),
            "action_types": {
                str(k): int(v)
                for k, v in actions["type"].value_counts(
                    dropna=False
                ).items()
            }
        }

    results["corporate_actions"] = action_results

    # Print and save
    print(json.dumps(results, indent=2, default=str))

    output = REPORTS / "reference_data_audit.json"

    with output.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, default=str)

    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    main()
