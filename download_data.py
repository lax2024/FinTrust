import json
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

from config import TICKERS, START_DATE, END_DATE, RAW_DIR, REPORT_DIR

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider": "Yahoo Finance via yfinance (unofficial access wrapper)",
        "tickers_requested": TICKERS,
        "start_date": START_DATE,
        "end_date_exclusive": END_DATE,
        "yfinance_version": yf.__version__,
        "files": {},
    }

    for ticker in TICKERS:
        print(f"Downloading {ticker} ...")
        df = yf.download(
            ticker,
            start=START_DATE,
            end=END_DATE,
            auto_adjust=False,
            actions=True,
            progress=False,
            threads=False,
        )
        if df.empty:
            print(f"WARNING: no data returned for {ticker}")
            manifest["files"][ticker] = {"status": "EMPTY"}
            continue

        # Flatten yfinance's occasional MultiIndex column structure.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [
                col[0] if col[0] in
                ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]
                else col[-1]
                for col in df.columns
            ]

        df.index.name = "Date"
        out = RAW_DIR / f"{ticker.replace('.', '_')}.csv"
        df.to_csv(out)
        manifest["files"][ticker] = {
            "status": "DOWNLOADED",
            "rows": int(len(df)),
            "first_date": str(df.index.min().date()),
            "last_date": str(df.index.max().date()),
            "csv": str(out.relative_to(ROOT)),
        }
        print(f"Saved {len(df)} rows -> {out}")

    (REPORT_DIR / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("\nDownload complete. Next run: python audit_data.py")

if __name__ == "__main__":
    from config import ROOT
    main()
