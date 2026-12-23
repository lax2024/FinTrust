from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports"

# Small pilot universe for testing the pipeline; NOT a final unbiased research universe.
TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
]
START_DATE = "2015-01-01"
# yfinance end date is exclusive. This cutoff includes data through 2026-12-04
# in principle; verify the actual latest date returned in the downloaded files.
END_DATE = "2026-12-05"

EXTREME_DAILY_RETURN = 0.20  # flag for review, never automatically delete
MAX_CALENDAR_GAP_DAYS = 5    # flag gaps for review
