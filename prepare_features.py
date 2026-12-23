"""Create time-safe features and chronological train/validation/test splits."""
import json
import numpy as np
import pandas as pd
from config import RAW_DIR, ROOT

OUT_DIR = ROOT / "data" / "model_ready"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def make_features(path):
    df = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    ticker = path.stem.replace("_NS", ".NS")

    # Adjust raw OHLC to account for corporate-action adjustment represented
    # by Adj Close / Close. Features use only current/past observations.
    factor = df["Adj Close"] / df["Close"]
    for col in ["Open", "High", "Low"]:
        df[f"adj_{col.lower()}"] = df[col] * factor

    px = df["Adj Close"]
    ret = px.pct_change()

    df["return_1d"] = ret
    df["return_2d"] = px.pct_change(2)
    df["return_5d"] = px.pct_change(5)
    df["return_10d"] = px.pct_change(10)
    df["volatility_5d"] = ret.rolling(5).std()
    df["volatility_20d"] = ret.rolling(20).std()
    df["momentum_5d"] = px / px.rolling(5).mean() - 1
    df["momentum_20d"] = px / px.rolling(20).mean() - 1
    df["intraday_range"] = (df["adj_high"] - df["adj_low"]) / px
    df["close_location"] = (px - df["adj_low"]) / (df["adj_high"] - df["adj_low"]).replace(0, np.nan)
    df["volume_change_1d"] = df["Volume"].pct_change()
    df["volume_change_5d"] = df["Volume"].pct_change(5)
    df["volume_ratio_20d"] = df["Volume"] / df["Volume"].rolling(20).mean()

    # Outcome label: next observed trading row's adjusted close direction.
    df["target_up"] = (px.shift(-1) > px).astype("Int64")
    df["ticker"] = ticker

    feature_cols = [
        "return_1d", "return_2d", "return_5d", "return_10d",
        "volatility_5d", "volatility_20d",
        "momentum_5d", "momentum_20d",
        "intraday_range", "close_location",
        "volume_change_1d", "volume_change_5d", "volume_ratio_20d",
    ]

    result = df[["Date", "ticker"] + feature_cols + ["target_up"]].copy()
    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.dropna(subset=feature_cols + ["target_up"]).copy()
    result["target_up"] = result["target_up"].astype(int)
    return result, feature_cols

def main():
    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError("No raw CSV files. Run download_data.py first.")

    pieces = []
    feature_cols = None
    for path in files:
        frame, cols = make_features(path)
        feature_cols = cols
        pieces.append(frame)
        print(f"{frame['ticker'].iloc[0]}: {len(frame)} feature rows")

    data = pd.concat(pieces, ignore_index=True).sort_values(["Date", "ticker"])
    dates = np.array(sorted(data["Date"].drop_duplicates()))
    n = len(dates)
    train_end = dates[int(n * 0.70) - 1]
    val_end = dates[int(n * 0.85) - 1]

    data["split"] = np.where(
        data["Date"] <= train_end, "train",
        np.where(data["Date"] <= val_end, "validation", "test")
    )

    # Ensure each date is assigned to exactly one split across all tickers.
    date_split_counts = data.groupby("Date")["split"].nunique()
    if (date_split_counts > 1).any():
        raise RuntimeError("Leakage risk: a date appears in more than one split.")

    for split in ["train", "validation", "test"]:
        part = data[data["split"] == split]
        out = OUT_DIR / f"{split}.csv"
        part.to_csv(out, index=False)
        print(f"{split}: {len(part)} rows; {part['Date'].min().date()} to {part['Date'].max().date()}")

    data.to_csv(OUT_DIR / "all_features_with_split.csv", index=False)
    metadata = {
        "feature_columns": feature_cols,
        "target_column": "target_up",
        "split_method": "chronological by unique trading date; pooled tickers share date boundaries",
        "train_end": str(pd.Timestamp(train_end).date()),
        "validation_end": str(pd.Timestamp(val_end).date()),
        "test_start": str(data.loc[data["split"] == "test", "Date"].min().date()),
        "unique_dates": int(n),
        "row_counts": data["split"].value_counts().to_dict(),
        "caution": "Pilot data only. No model has been trained; test set must remain untouched until final evaluation."
    }
    (OUT_DIR / "split_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\\nFeature and split files saved in:", OUT_DIR)
    print("Features:", ", ".join(feature_cols))
    print("Label:", "target_up (do not include as a feature)")

if __name__ == "__main__":
    main()
