from pathlib import Path
import polars as pl

SOURCE = Path("data/tejhq_sample/nse_eq_2024_sample.parquet")
OUT_DIR = Path("reports/tejhq_sample_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not SOURCE.exists():
    raise FileNotFoundError(f"Sample not found: {SOURCE}")

df = pl.read_parquet(SOURCE)
print("=" * 65)
print("FINTRUST — TEJHQ NSE EQ 2024 SAMPLE AUDIT")
print("=" * 65)
print(f"Rows: {df.height:,}")
print(f"Distinct symbols: {df['symbol'].n_unique():,}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Series values: {df['series'].unique().sort().to_list()}")

# 1. Schema and nulls
print("\n[1] Null counts in required fields")
required = ["date", "symbol", "series", "open", "high", "low", "close", "volume"]
null_counts = df.select([
    pl.col(c).null_count().alias(c) for c in required if c in df.columns
])
print(null_counts)

# 2. Duplicate symbol-date keys
dupes = (
    df.group_by(["symbol", "date"])
      .len()
      .filter(pl.col("len") > 1)
      .sort("len", descending=True)
)
print(f"\n[2] Duplicate (symbol, date) keys: {dupes.height:,}")
if dupes.height:
    print(dupes.head(20))
dupes.write_csv(OUT_DIR / "duplicate_symbol_date_keys.csv")

# 3. OHLC and numeric sanity checks
bad_ohlc = df.filter(
    (pl.col("open") <= 0) | (pl.col("high") <= 0) |
    (pl.col("low") <= 0) | (pl.col("close") <= 0) |
    (pl.col("high") < pl.max_horizontal("open", "low", "close")) |
    (pl.col("low") > pl.min_horizontal("open", "high", "close"))
)
bad_volume = df.filter(pl.col("volume") < 0)
bad_turnover = df.filter(pl.col("turnover") < 0)
print(f"\n[3] Invalid/nonpositive OHLC rows: {bad_ohlc.height:,}")
print(f"    Negative volume rows: {bad_volume.height:,}")
print(f"    Negative turnover rows: {bad_turnover.height:,}")
bad_ohlc.write_csv(OUT_DIR / "invalid_ohlc_rows.csv")
bad_volume.write_csv(OUT_DIR / "negative_volume_rows.csv")
bad_turnover.write_csv(OUT_DIR / "negative_turnover_rows.csv")

# 4. Series integrity and date distribution
non_eq = df.filter(pl.col("series") != "EQ")
print(f"\n[4] Rows not marked EQ: {non_eq.height:,}")
daily = df.group_by("date").len().sort("date")
print(f"    Distinct dates: {daily.height:,}")
print("    First 10 date-level row counts:")
print(daily.head(10))
daily.write_csv(OUT_DIR / "rows_per_date.csv")

# 5. Coverage per symbol (descriptive, not a quality verdict)
coverage = (
    df.group_by("symbol")
      .agg(
          pl.len().alias("rows"),
          pl.col("date").min().alias("first_date"),
          pl.col("date").max().alias("last_date"),
          pl.col("isin").drop_nulls().n_unique().alias("unique_isin_count"),
      )
      .sort("rows", descending=True)
)
print("\n[5] Symbol coverage summary")
print(coverage.select([
    pl.col("rows").min().alias("min_rows_per_symbol"),
    pl.col("rows").median().alias("median_rows_per_symbol"),
    pl.col("rows").max().alias("max_rows_per_symbol"),
]))
print("    15 symbols with most rows:")
print(coverage.head(15))
coverage.write_csv(OUT_DIR / "symbol_coverage.csv")

# 6. Compact machine-readable summary
summary = pl.DataFrame({
    "metric": [
        "rows", "unique_symbols", "unique_dates", "duplicate_symbol_date_keys",
        "invalid_ohlc_rows", "negative_volume_rows", "negative_turnover_rows",
        "non_eq_rows",
    ],
    "value": [
        df.height, df["symbol"].n_unique(), daily.height, dupes.height,
        bad_ohlc.height, bad_volume.height, bad_turnover.height, non_eq.height,
    ],
})
summary.write_csv(OUT_DIR / "audit_summary.csv")

print(f"\nAudit files saved to: {OUT_DIR.resolve()}")
print("This is a structural sample audit only; it does not validate corporate-action")
print("adjustments, delisted-stock completeness, or point-in-time universe selection.")
