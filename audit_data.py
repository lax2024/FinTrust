import json
import pandas as pd
import numpy as np

from config import RAW_DIR, REPORT_DIR, EXTREME_DAILY_RETURN, MAX_CALENDAR_GAP_DAYS

REQUIRED = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]

def audit_file(path):
    df = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
    ticker = path.stem.replace("_NS", ".NS")
    issues = []
    report = {
        "ticker": ticker,
        "rows": int(len(df)),
        "first_date": str(df["Date"].min().date()) if len(df) else None,
        "last_date": str(df["Date"].max().date()) if len(df) else None,
        "duplicate_dates": int(df["Date"].duplicated().sum()),
        "missing_required_columns": [c for c in REQUIRED if c not in df.columns],
        "missing_values_by_column": {},
        "negative_or_zero_prices": 0,
        "ohlc_logic_violations": 0,
        "negative_volume_rows": 0,
        "extreme_daily_returns": 0,
        "large_calendar_gaps": 0,
        "review_notes": [],
    }

    if df.empty:
        report["review_notes"].append("EMPTY FILE")
        return report

    for col in REQUIRED:
        if col in df.columns:
            report["missing_values_by_column"][col] = int(df[col].isna().sum())

    price_cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close"] if c in df.columns]
    if price_cols:
        report["negative_or_zero_prices"] = int((df[price_cols] <= 0).any(axis=1).sum())

    if all(c in df.columns for c in ["High", "Low", "Open", "Close"]):
        bad = (
            (df["High"] < df[["Open", "Low", "Close"]].max(axis=1)) |
            (df["Low"] > df[["Open", "High", "Close"]].min(axis=1))
        )
        report["ohlc_logic_violations"] = int(bad.sum())

    if "Volume" in df.columns:
        report["negative_volume_rows"] = int((df["Volume"] < 0).sum())

    if "Adj Close" in df.columns:
        returns = df["Adj Close"].pct_change()
        report["extreme_daily_returns"] = int((returns.abs() > EXTREME_DAILY_RETURN).sum())
        if report["extreme_daily_returns"]:
            report["review_notes"].append(
                "Extreme return(s) flagged for inspection; genuine market events must not be deleted automatically."
            )

    gaps = df["Date"].diff().dt.days
    report["large_calendar_gaps"] = int((gaps > MAX_CALENDAR_GAP_DAYS).sum())
    if report["large_calendar_gaps"]:
        report["review_notes"].append(
            "Calendar gaps may include weekends/holidays; inspect rather than assume data loss."
        )

    return report

def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    reports = [audit_file(p) for p in sorted(RAW_DIR.glob("*.csv"))]
    if not reports:
        print("No CSV files found. Run python download_data.py first.")
        return

    out_json = REPORT_DIR / "data_audit.json"
    out_csv = REPORT_DIR / "data_audit_summary.csv"
    out_json.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    pd.DataFrame(reports).to_csv(out_csv, index=False)

    print("\n=== FINTRUST DATA AUDIT ===")
    for r in reports:
        print(
            f'{r["ticker"]}: rows={r["rows"]}, '
            f'dates={r["first_date"]} to {r["last_date"]}, '
            f'duplicates={r["duplicate_dates"]}, '
            f'extreme returns={r["extreme_daily_returns"]}'
        )
        if r["review_notes"]:
            for note in r["review_notes"]:
                print("  REVIEW:", note)
    print(f"\nFull reports saved to: {out_json} and {out_csv}")
    print("REVIEW means inspect the observation; it does not mean automatically delete it.")

if __name__ == "__main__":
    main()
