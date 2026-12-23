"""
FinTrust — Milestone 2: download and inspect a small NSE dataset sample.

Downloads only one year (2024) of NSE raw bhavcopy data from the public
TejHQ Hugging Face dataset, then filters to NSE EQ series and saves locally.
It does NOT download the full 7.4M-row dataset and does NOT overwrite pilot data.

Run from the FinTrust project root:
    python download_nse_sample.py
"""

from pathlib import Path
import sys

try:
    import polars as pl
except ImportError:
    print("Missing dependency: polars")
    print("Install it inside your active project environment with:")
    print("    python -m pip install polars huggingface-hub")
    sys.exit(1)

PROJECT_ROOT = Path.cwd()
DATA_DIR = PROJECT_ROOT / "data" / "tejhq_sample"
OUTPUT_FILE = DATA_DIR / "nse_eq_2024_sample.parquet"

# Official file layout documented on the dataset card.
SOURCE = "hf://datasets/tejhq/indian-markets/nse/year=2024/nse_2024.parquet"

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        print(f"Output already exists; refusing to overwrite:\n{OUTPUT_FILE}")
        print("If you intentionally want a fresh download, rename or move this file first.")
        return

    print("FinTrust dataset sample download")
    print("Source: TejHQ Indian Markets — NSE raw prices")
    print("Scope: year 2024 only; NSE series EQ")
    print("This is a sample, not the full research dataset.\n")

    try:
        df = pl.read_parquet(SOURCE)
    except Exception as exc:
        print("\nCould not read the remote Parquet file.")
        print("Check your internet connection and that polars/huggingface-hub are installed.")
        print(f"Technical message: {exc}")
        sys.exit(2)

    print(f"Rows fetched for 2024: {df.height:,}")
    print(f"Columns: {df.columns}")

    # Keep ordinary NSE equity shares. Exclude BE/BZ series at this stage.
    if "series" not in df.columns:
        raise ValueError("Expected 'series' column was not found in source data.")
    eq = df.filter(pl.col("series") == "EQ")

    # Keep a transparent sample period; no model features or labels are created here.
    eq = eq.filter(
        (pl.col("date") >= pl.date(2024, 1, 1))
        & (pl.col("date") <= pl.date(2024, 12, 31))
    ).sort(["date", "symbol"])

    eq.write_parquet(OUTPUT_FILE)

    print(f"\nSaved EQ sample: {eq.height:,} rows")
    print(f"Distinct symbols: {eq.select(pl.col('symbol').n_unique()).item():,}")
    print(f"Date range: {eq.select(pl.col('date').min()).item()} to "
          f"{eq.select(pl.col('date').max()).item()}")
    print(f"Saved to: {OUTPUT_FILE}")
    print("\nNext milestone: audit this sample's rows, columns, missing values,")
    print("duplicates, OHLC consistency, and date coverage before expanding.")

if __name__ == "__main__":
    main()
