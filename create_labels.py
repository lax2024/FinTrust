"""Create next-trading-row direction labels for FinTrust pilot data.

The target uses adjusted close at t+1 versus adjusted close at t.
Target is an outcome column, never a model feature.
"""
import pandas as pd
from config import RAW_DIR, ROOT

OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    paths = sorted(RAW_DIR.glob("*.csv"))
    if not paths:
        raise FileNotFoundError("No raw CSVs found. Run download_data.py first.")

    outputs = []
    for path in paths:
        df = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
        ticker = path.stem.replace("_NS", ".NS")

        if "Adj Close" not in df.columns:
            raise ValueError(f"{path.name} has no 'Adj Close' column.")

        # The next row is the next observed trading session, not next calendar day.
        df["next_adj_close"] = df["Adj Close"].shift(-1)
        df["next_day_return"] = df["next_adj_close"] / df["Adj Close"] - 1
        df["target_up"] = (df["next_adj_close"] > df["Adj Close"]).astype("Int64")

        # Last observation has no future outcome; exclude it from labeled rows.
        labeled = df.dropna(subset=["next_adj_close"]).copy()
        labeled["ticker"] = ticker

        # Keep outcome fields for label inspection. Do NOT use next_adj_close or
        # next_day_return as predictors; target_up is the label, not a feature.
        labeled = labeled[[
            "Date", "ticker", "Adj Close", "next_adj_close",
            "next_day_return", "target_up"
        ]]
        out = OUT_DIR / f"{path.stem}_labeled.csv"
        labeled.to_csv(out, index=False)
        outputs.append(labeled)
        print(f"{ticker}: {len(labeled)} labeled rows -> {out}")

    combined = pd.concat(outputs, ignore_index=True)
    combined_path = OUT_DIR / "pilot_labels_all_stocks.csv"
    combined.to_csv(combined_path, index=False)

    print("\nCombined label dataset:", combined_path)
    print("Rows:", len(combined))
    print("Target distribution:")
    print(combined["target_up"].value_counts(normalize=True).sort_index().rename("fraction"))
    print("\nReminder: label is an outcome, not a model input.")
    print("This label defines direction only; it does not define costly prediction failure.")

if __name__ == "__main__":
    main()
