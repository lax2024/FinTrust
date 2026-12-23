from pathlib import Path
import polars as pl

BASE = Path("data/tejhq_sample/reference_files")
PRICE_PATH = BASE / "nse_adjusted_2024.parquet"
ACTION_PATH = BASE / "nse_actions_2024.parquet"
UNIVERSE_PATH = BASE / "nse_liquid_universe.parquet"
OUT = Path("reports/tejhq_sample_audit")
OUT.mkdir(parents=True, exist_ok=True)

prices = pl.read_parquet(PRICE_PATH).sort(["symbol", "date"])
actions = pl.read_parquet(ACTION_PATH)
universe = pl.read_parquet(UNIVERSE_PATH)

print("=" * 68)
print("FINTRUST — ADJUSTMENT BEHAVIOR AND POINT-IN-TIME UNIVERSE CHECK")
print("=" * 68)

# A. Check whether adjusted close appears to equal raw close times factor.
if {"close", "adj_close", "adj_factor_cumulative"}.issubset(prices.columns):
    check = prices.with_columns(
        (pl.col("close") * pl.col("adj_factor_cumulative")).alias("close_times_factor")
    ).with_columns(
        (pl.col("adj_close") - pl.col("close_times_factor")).abs().alias("abs_difference")
    )
    print("\n[A] adj_close versus close × cumulative factor")
    print("  Median absolute difference:", check["abs_difference"].median())
    print("  99th percentile absolute difference:", check["abs_difference"].quantile(0.99))
    print("  Maximum absolute difference:", check["abs_difference"].max())
    check.select(["date", "symbol", "close", "adj_close",
                  "adj_factor_cumulative", "close_times_factor",
                  "abs_difference"]).head(1000).write_csv(
        OUT / "adjustment_factor_formula_sample.csv"
    )
else:
    print("\n[A] Required adjustment columns not all present.")

# B. Inspect split/bonus events and returns around event dates.
corporate = actions.filter(pl.col("type").is_in(["split", "bonus"]))
print(f"\n[B] Split/bonus action rows in the 2024 action file: {corporate.height:,}")

event_rows = []
for row in corporate.iter_rows(named=True):
    symbol = row.get("symbol")
    event_date = row.get("ex_date")
    if symbol is None or event_date is None:
        continue
    stock = prices.filter(pl.col("symbol") == symbol).sort("date")
    before = stock.filter(pl.col("date") < event_date).tail(1)
    on_or_after = stock.filter(pl.col("date") >= event_date).head(1)
    if before.height == 0 or on_or_after.height == 0:
        event_rows.append({
            "symbol": symbol, "ex_date": event_date, "type": row.get("type"),
            "status": "no adjacent price observation found"
        })
        continue
    b = before.row(0, named=True)
    a = on_or_after.row(0, named=True)
    raw_return = a["close"] / b["close"] - 1 if b["close"] else None
    adj_return = a["adj_close"] / b["adj_close"] - 1 if b["adj_close"] else None
    event_rows.append({
        "symbol": symbol,
        "ex_date": event_date,
        "type": row.get("type"),
        "ratio_num": row.get("ratio_num"),
        "ratio_den": row.get("ratio_den"),
        "price_before_date": b["date"],
        "price_after_date": a["date"],
        "raw_close_before": b["close"],
        "raw_close_after": a["close"],
        "adj_close_before": b["adj_close"],
        "adj_close_after": a["adj_close"],
        "raw_return_across_observations": raw_return,
        "adjusted_return_across_observations": adj_return,
        "status": "matched"
    })

events_df = pl.DataFrame(event_rows) if event_rows else pl.DataFrame()
events_df.write_csv(OUT / "split_bonus_adjustment_checks.csv")
if events_df.height:
    print("  Events with matched adjacent observations:",
          events_df.filter(pl.col("status") == "matched").height)
    print("  Saved event-level comparison to split_bonus_adjustment_checks.csv")
    print("  Review the largest absolute raw-versus-adjusted return differences:")
    matched = events_df.filter(pl.col("status") == "matched")
    if "raw_return_across_observations" in matched.columns:
        matched = matched.with_columns(
            (pl.col("raw_return_across_observations") -
             pl.col("adjusted_return_across_observations")).abs().alias("return_difference")
        ).sort("return_difference", descending=True)
        print(matched.head(12))
else:
    print("  No event rows available to compare.")

# C. Validate universe interval/rank structure.
print("\n[C] Liquidity-universe structure")
print("  Rows:", universe.height)
print("  Unique rebalance dates:", universe["rebalance_date"].n_unique())
print("  Date range:", universe["rebalance_date"].min(), "to",
      universe["rebalance_date"].max())

dupe_rank = (
    universe.group_by(["rebalance_date", "rank"])
    .len()
    .filter(pl.col("len") > 1)
)
dupe_symbol = (
    universe.group_by(["rebalance_date", "symbol"])
    .len()
    .filter(pl.col("len") > 1)
)
print("  Duplicate rebalance-date/rank pairs:", dupe_rank.height)
print("  Duplicate rebalance-date/symbol pairs:", dupe_symbol.height)
dupe_rank.write_csv(OUT / "universe_duplicate_rank_keys.csv")
dupe_symbol.write_csv(OUT / "universe_duplicate_symbol_keys.csv")

# Snapshot active membership on each 2024 rebalance date.
snapshots = (
    universe.group_by("rebalance_date")
    .agg(
        pl.len().alias("members"),
        pl.col("rank").min().alias("min_rank"),
        pl.col("rank").max().alias("max_rank"),
    )
    .filter(
        (pl.col("rebalance_date") >= pl.date(2024, 1, 1)) &
        (pl.col("rebalance_date") <= pl.date(2024, 12, 31))
    )
    .sort("rebalance_date")
)
print("\n  2024 rebalance snapshots:")
print(snapshots)
snapshots.write_csv(OUT / "universe_2024_snapshots.csv")

# Check interval fields and interval ordering.
if "valid_to" in universe.columns:
    invalid_interval = universe.filter(pl.col("valid_to") < pl.col("rebalance_date"))
    print("  Intervals with valid_to before rebalance_date:", invalid_interval.height)
    invalid_interval.write_csv(OUT / "universe_invalid_intervals.csv")

print(f"\nReports written to: {OUT.resolve()}")
print("Interpretation: diagnostics only. No final universe, features, or labels are built.")
