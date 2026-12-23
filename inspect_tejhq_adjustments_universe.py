from pathlib import Path
import polars as pl

BASE = "hf://datasets/tejhq/indian-markets"
RAW_SAMPLE = Path("data/tejhq_sample/nse_eq_2024_sample.parquet")
OUT = Path("data/tejhq_sample/reference_files")
OUT.mkdir(parents=True, exist_ok=True)

REMOTE_FILES = {
    "adjusted": f"{BASE}/prices_adjusted/nse_2024.parquet",
    "actions": f"{BASE}/actions/nse_2024.parquet",
    "universe": f"{BASE}/universe/nse_liquid.parquet",
}
LOCAL_FILES = {
    "adjusted": OUT / "nse_adjusted_2024.parquet",
    "actions": OUT / "nse_actions_2024.parquet",
    "universe": OUT / "nse_liquid_universe.parquet",
}

def get_remote(path: str) -> pl.DataFrame:
    # Read from the Hugging Face parquet tree using Polars' HF filesystem support.
    return pl.read_parquet(path)

print("=" * 68)
print("FINTRUST — ADJUSTMENT / CORPORATE ACTION / UNIVERSE INSPECTION")
print("=" * 68)
print("Downloading only the 2024 adjusted-price and action files,")
print("plus the NSE monthly point-in-time liquidity-universe file.")

for key, remote in REMOTE_FILES.items():
    local = LOCAL_FILES[key]
    if local.exists():
        print(f"\nAlready present, keeping existing file: {local}")
    else:
        print(f"\nReading: {remote}")
        data = get_remote(remote)
        data.write_parquet(local)
        print(f"Saved: {local} ({data.height:,} rows)")
    data = pl.read_parquet(local)
    print(f"{key.upper()} rows: {data.height:,}")
    print(f"{key.upper()} columns: {data.columns}")

# Report adjusted price coverage and basic validity
adj = pl.read_parquet(LOCAL_FILES["adjusted"])
print("\n[1] Adjusted-price fields")
for field in ["adj_close", "adj_factor_cumulative", "close", "date", "symbol", "isin"]:
    if field in adj.columns:
        print(f"  {field}: present")
    else:
        print(f"  {field}: NOT FOUND")
if "adj_close" in adj.columns:
    print("  adj_close nulls:", adj["adj_close"].null_count())
    print("  adj_close <= 0:", adj.filter(pl.col("adj_close") <= 0).height)
if "adj_factor_cumulative" in adj.columns:
    print("  adjustment-factor nulls:", adj["adj_factor_cumulative"].null_count())
    print("  distinct adjustment factors:", adj["adj_factor_cumulative"].n_unique())

# Show action types and event counts
actions = pl.read_parquet(LOCAL_FILES["actions"])
print("\n[2] Corporate-action types (2024 file)")
if "type" in actions.columns:
    print(actions.group_by("type").len().sort("len", descending=True))
else:
    print("Expected 'type' field not found; inspect printed columns above.")

# Inspect point-in-time universe fields, date coverage, rank distribution
universe = pl.read_parquet(LOCAL_FILES["universe"])
print("\n[3] Point-in-time universe")
for field in ["rebalance_date", "valid_to", "rank", "symbol", "isin", "avg_turnover_63d"]:
    print(f"  {field}: {'present' if field in universe.columns else 'NOT FOUND'}")
if "rebalance_date" in universe.columns:
    print("  rebalance date range:", universe["rebalance_date"].min(), "to", universe["rebalance_date"].max())
if "rank" in universe.columns:
    print("  maximum rank:", universe["rank"].max())
    print("  rows with rank <= 500:", universe.filter(pl.col("rank") <= 500).height)

# Match our raw 2024 EQ sample to the adjusted data, preserving raw sample.
if RAW_SAMPLE.exists() and {"date", "symbol"}.issubset(adj.columns):
    raw = pl.read_parquet(RAW_SAMPLE)
    keys = ["date", "symbol"]
    raw_keys = raw.select(keys).unique()
    adj_keys = adj.select(keys).unique()
    matched = raw_keys.join(adj_keys, on=keys, how="inner").height
    unmatched = raw_keys.join(adj_keys, on=keys, how="anti").height
    print("\\n[4] Raw sample ↔ adjusted 2024 date/symbol key match")
    print(f"  Unique raw sample keys: {raw_keys.height:,}")
    print(f"  Matched keys: {matched:,}")
    print(f"  Unmatched keys: {unmatched:,}")
else:
    print("\n[4] Key-match skipped: raw sample or adjusted date/symbol columns unavailable.")

print(f"\nFiles saved under: {OUT.resolve()}")
print("These are source-inspection downloads, not the final model dataset.")
print("Do not merge them into the pilot or calculate final test metrics yet.")
