from pathlib import Path
import polars as pl

PRICE = Path("data/tejhq_sample/reference_files/nse_adjusted_2024.parquet")
UNIVERSE = Path("data/tejhq_sample/reference_files/nse_liquid_universe.parquet")
OUTDIR = Path("data/tejhq_sample/candidate_2024")
REPORT = Path("reports/tejhq_sample_audit")
OUTDIR.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)
OUTPUT = OUTDIR / "nse_top500_point_in_time_2024.parquet"

prices = pl.read_parquet(PRICE).filter(pl.col("series") == "EQ")
universe = pl.read_parquet(UNIVERSE)

# Restrict membership records to snapshots whose validity overlaps 2024.
# Keep membership dates explicit and filter observations by the supplied interval.
u24 = universe.filter(
    (pl.col("rebalance_date") <= pl.date(2024, 12, 31)) &
    (pl.col("valid_to") >= pl.date(2024, 1, 1))
)

print("=" * 68)
print("FINTRUST — 2024 POINT-IN-TIME UNIVERSE CANDIDATE BUILD")
print("=" * 68)
print("Price rows (EQ):", f"{prices.height:,}")
print("Overlapping universe membership rows:", f"{u24.height:,}")
print("\nMembership interval examples:")
print(
    u24.select(["rebalance_date", "valid_to", "rank", "symbol", "isin"])
       .sort(["rebalance_date", "rank"])
       .head(12)
)

# Match by ISIN where available to reduce symbol-change ambiguity.
# Preserve the source symbol as well as the universe symbol for audit.
price_has_isin = "isin" in prices.columns
univ_has_isin = "isin" in u24.columns

if price_has_isin and univ_has_isin:
    join_key = "isin"
    p = prices.filter(pl.col("isin").is_not_null() & (pl.col("isin") != ""))
    u = u24.filter(pl.col("isin").is_not_null() & (pl.col("isin") != ""))
else:
    join_key = "symbol"
    p, u = prices, u24

# Date × identifier join, then retain only rows whose membership interval
# contains the price observation date.
joined = p.join(
    u.select([
        join_key,
        "rebalance_date",
        "valid_to",
        "rank",
        pl.col("symbol").alias("universe_symbol"),
        pl.col("avg_turnover_63d"),
    ]),
    on=join_key,
    how="inner",
)
candidate = joined.filter(
    (pl.col("date") >= pl.col("rebalance_date")) &
    (pl.col("date") <= pl.col("valid_to")) &
    (pl.col("date") >= pl.date(2024, 1, 1)) &
    (pl.col("date") <= pl.date(2024, 12, 31))
)

# A stock should have only one active universe membership per observation date.
dup = (
    candidate.group_by(["date", join_key])
    .len()
    .filter(pl.col("len") > 1)
)
print("\n[1] Candidate membership result")
print("Rows:", f"{candidate.height:,}")
print("Unique symbols:", f"{candidate['symbol'].n_unique():,}")
print("Distinct dates:", candidate["date"].n_unique())
print("Duplicate date/identifier membership rows:", dup.height)
dup.write_csv(REPORT / "candidate_2024_duplicate_membership.csv")

# Daily breadth and coverage.
daily = (
    candidate.group_by("date")
    .agg(
        pl.len().alias("rows"),
        pl.col("symbol").n_unique().alias("unique_symbols"),
        pl.col("rank").min().alias("min_rank"),
        pl.col("rank").max().alias("max_rank"),
    )
    .sort("date")
)
print("\n[2] Daily candidate breadth (first 12 dates)")
print(daily.head(12))
print("\nDaily breadth summary:")
print(daily.select([
    pl.col("unique_symbols").min().alias("min_symbols_per_date"),
    pl.col("unique_symbols").median().alias("median_symbols_per_date"),
    pl.col("unique_symbols").max().alias("max_symbols_per_date"),
]))
daily.write_csv(REPORT / "candidate_2024_daily_breadth.csv")

# Missing price coverage: members listed in each active interval but no EQ price
# for the date is not automatically a defect; report observed breadth only.
candidate = candidate.sort(["date", "symbol"])
candidate.write_parquet(OUTPUT)
print(f"\nSaved candidate panel: {OUTPUT}")
print("This is a 2024 construction check only, not the full multi-year dataset.")
print("No features, labels, model training, or test evaluation were performed.")
