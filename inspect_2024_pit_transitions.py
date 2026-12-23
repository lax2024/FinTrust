import polars as pl
from pathlib import Path

ROOT = Path(".")
PANEL = ROOT / "data/tejhq_sample/candidate_2024/nse_top500_point_in_time_2024.parquet"
UNIVERSE = ROOT / "data/tejhq_sample/reference_files/nse_liquid_universe.parquet"

if not PANEL.exists():
    raise FileNotFoundError(f"Candidate panel not found: {PANEL}")
if not UNIVERSE.exists():
    raise FileNotFoundError(f"Universe source not found: {UNIVERSE}")

panel = pl.read_parquet(PANEL)
universe = pl.read_parquet(UNIVERSE)

print("=" * 68)
print("FINTRUST — 2024 PIT MEMBERSHIP TRANSITION & COVERAGE CHECK")
print("=" * 68)

print("\n[1] Candidate panel schema and date range")
print(panel.schema)
print("Rows:", panel.height)
print("Date range:", panel["date"].min(), "to", panel["date"].max())
print("Unique symbols:", panel["symbol"].n_unique())

print("\n[2] Monthly universe snapshots relevant to 2024")
u = universe.filter(
    (pl.col("rebalance_date") <= pl.date(2024, 12, 31)) &
    (pl.col("valid_to") >= pl.date(2024, 1, 1))
)
monthly = (
    u.group_by("rebalance_date")
     .agg([
         pl.len().alias("membership_rows"),
         pl.col("symbol").n_unique().alias("unique_symbols"),
         pl.col("rank").min().alias("min_rank"),
         pl.col("rank").max().alias("max_rank"),
         pl.col("valid_to").min().alias("interval_start_end_min"),
         pl.col("valid_to").max().alias("interval_end_max"),
     ])
     .sort("rebalance_date")
)
print(monthly)

print("\n[3] Membership interval date boundaries")
print("The source stores rebalance_date and valid_to. This check reports")
print("their literal dates; it does not assume whether membership is")
print("effective at start-of-day, close, or next trading session.")
print(
    u.select([
        pl.col("rebalance_date").min().alias("earliest_rebalance"),
        pl.col("rebalance_date").max().alias("latest_rebalance"),
        pl.col("valid_to").min().alias("earliest_valid_to"),
        pl.col("valid_to").max().alias("latest_valid_to"),
    ])
)

print("\n[4] Monthly membership turnover (symbols added/removed)")
monthly_dates = (
    u.select("rebalance_date").unique().sort("rebalance_date")["rebalance_date"].to_list()
)
for i, d in enumerate(monthly_dates):
    current = set(
        u.filter(pl.col("rebalance_date") == d)["symbol"].drop_nulls().to_list()
    )
    if i == 0:
        print(f"{d}: first snapshot, {len(current)} symbols")
        previous = current
        continue
    added = current - previous
    removed = previous - current
    print(f"{d}: {len(current)} members | added {len(added)} | removed {len(removed)}")
    if added:
        print("  sample added:", sorted(added)[:8])
    if removed:
        print("  sample removed:", sorted(removed)[:8])
    previous = current

print("\n[5] Daily candidate breadth distribution")
breadth = (
    panel.group_by("date")
         .agg(pl.col("symbol").n_unique().alias("symbols"))
         .sort("date")
)
print(breadth.select([
    pl.col("symbols").min().alias("min"),
    pl.col("symbols").median().alias("median"),
    pl.col("symbols").max().alias("max"),
    (pl.col("symbols") < 500).sum().alias("dates_below_500"),
    (pl.col("symbols") >= 495).sum().alias("dates_at_least_495"),
]))
print("\nLowest-breadth dates:")
print(breadth.sort("symbols").head(15))

print("\n[6] Panel row count by month")
print(
    panel.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
         .group_by("month")
         .agg([
             pl.len().alias("rows"),
             pl.col("symbol").n_unique().alias("unique_symbols"),
             pl.col("date").n_unique().alias("dates"),
         ])
         .sort("month")
)

print("\n[7] Duplicate and key integrity checks")
key_cols = ["date", "symbol"]
duplicates = panel.group_by(key_cols).len().filter(pl.col("len") > 1)
print("Duplicate date/symbol keys:", duplicates.height)
print("Null date:", panel["date"].null_count())
print("Null symbol:", panel["symbol"].null_count())
print("Null ISIN:", panel["isin"].null_count() if "isin" in panel.columns else "isin column absent")

print("\n[8] Membership record consistency")
if {"rebalance_date", "valid_to", "symbol"}.issubset(u.columns):
    invalid = u.filter(pl.col("valid_to") < pl.col("rebalance_date"))
    print("Intervals ending before rebalance date:", invalid.height)
    overlap_dupes = u.group_by(["rebalance_date", "symbol"]).len().filter(pl.col("len") > 1)
    print("Duplicate symbol within a snapshot:", overlap_dupes.height)

print("\nSaved panel remains unchanged. This script is diagnostic only.")
print("No feature engineering, labels, model fitting, or test evaluation.")
