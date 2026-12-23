"""Exploratory reliability analysis for FinTrust.

Uses validation.csv only. It does not load test.csv or change the model.
Outputs confidence-bin, volatility-bin, and per-stock summaries.
"""
from pathlib import Path
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, brier_score_loss

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "model_ready"
MODEL_PATH = ROOT / "reports" / "baseline" / "logistic_regression_pipeline.joblib"
OUT_DIR = ROOT / "reports" / "reliability_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "return_1d", "return_2d", "return_5d", "return_10d",
    "volatility_5d", "volatility_20d",
    "momentum_5d", "momentum_20d",
    "intraday_range", "close_location",
    "volume_change_1d", "volume_change_5d", "volume_ratio_20d",
]
TARGET = "target_up"

def main():
    val = pd.read_csv(DATA_DIR / "validation.csv", parse_dates=["Date"])
    model = joblib.load(MODEL_PATH)

    y = val[TARGET].astype(int)
    probabilities = model.predict_proba(val[FEATURES])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    val = val.copy()
    val["predicted_probability_up"] = probabilities
    val["predicted_up"] = predictions
    val["correct"] = (val["predicted_up"] == y).astype(int)
    val["confidence"] = val["predicted_probability_up"].apply(
        lambda p: max(p, 1 - p)
    )
    val["brier_component"] = (val["predicted_probability_up"] - y) ** 2

    # Confidence bands are descriptive. They are not a claim that confidence
    # is calibrated or that a prediction is safe to trade.
    val["confidence_band"] = pd.cut(
        val["confidence"],
        bins=[0.5, 0.55, 0.60, 0.70, 0.80, 1.000001],
        labels=["50-55%", "55-60%", "60-70%", "70-80%", "80%+"],
        include_lowest=True,
    )
    confidence_summary = val.groupby(
        "confidence_band", observed=False
    ).agg(
        rows=("correct", "size"),
        accuracy=("correct", "mean"),
        mean_confidence=("confidence", "mean"),
        mean_brier=("brier_component", "mean"),
        mean_probability_up=("predicted_probability_up", "mean"),
    ).reset_index()

    # Use volatility_20d as an observable context proxy. Quantile bins are
    # calculated on validation data solely for descriptive analysis.
    val["volatility_regime"] = pd.qcut(
        val["volatility_20d"], q=4,
        labels=["Q1_low", "Q2", "Q3", "Q4_high"],
        duplicates="drop",
    )
    volatility_summary = val.groupby(
        "volatility_regime", observed=False
    ).agg(
        rows=("correct", "size"),
        accuracy=("correct", "mean"),
        mean_volatility_20d=("volatility_20d", "mean"),
        mean_confidence=("confidence", "mean"),
        mean_brier=("brier_component", "mean"),
    ).reset_index()

    # Detect a stock/ticker column without assuming its exact header.
    candidates = ["Ticker", "ticker", "Symbol", "symbol", "Stock", "stock"]
    ticker_col = next((c for c in candidates if c in val.columns), None)
    if ticker_col:
        stock_summary = val.groupby(ticker_col).agg(
            rows=("correct", "size"),
            accuracy=("correct", "mean"),
            mean_confidence=("confidence", "mean"),
            mean_brier=("brier_component", "mean"),
        ).reset_index()
    else:
        stock_summary = pd.DataFrame({
            "note": ["No recognized ticker column found; per-stock breakdown skipped."]
        })

    overall = pd.DataFrame([{
        "validation_rows": len(val),
        "accuracy": accuracy_score(y, predictions),
        "brier_score": brier_score_loss(y, probabilities),
        "mean_confidence": val["confidence"].mean(),
        "mean_volatility_20d": val["volatility_20d"].mean(),
        "warning": "Exploratory validation analysis; not a trading signal or final test."
    }])

    overall.to_csv(OUT_DIR / "overall.csv", index=False)
    confidence_summary.to_csv(OUT_DIR / "confidence_bands.csv", index=False)
    volatility_summary.to_csv(OUT_DIR / "volatility_regimes.csv", index=False)
    stock_summary.to_csv(OUT_DIR / "by_stock.csv", index=False)

    print("FINTRUST VALIDATION RELIABILITY EXPLORATION")
    print("Validation only. The test split was not loaded.")
    print("\nOverall:")
    print(overall.to_string(index=False))
    print("\nBy confidence band:")
    print(confidence_summary.to_string(index=False))
    print("\nBy volatility regime:")
    print(volatility_summary.to_string(index=False))
    print("\nBy stock:")
    print(stock_summary.to_string(index=False))
    print("\nFiles saved to:", OUT_DIR)

if __name__ == "__main__":
    main()
