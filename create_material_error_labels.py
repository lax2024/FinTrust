"""Create an outcome-based material-error label for FinTrust validation.

Threshold is estimated only from training rows: 90th percentile of absolute
next-day returns. Validation labels are used only for analysis, never as model
features. Test split is not loaded.
"""
from pathlib import Path
import json
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TRAIN_PATH = DATA / "model_ready" / "train.csv"
VAL_PATH = DATA / "model_ready" / "validation.csv"
LABEL_PATH = DATA / "processed" / "pilot_labels_all_stocks.csv"
MODEL_PATH = ROOT / "reports" / "baseline" / "logistic_regression_pipeline.joblib"
OUT = ROOT / "reports" / "failure_labels"
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "return_1d", "return_2d", "return_5d", "return_10d",
    "volatility_5d", "volatility_20d",
    "momentum_5d", "momentum_20d",
    "intraday_range", "close_location",
    "volume_change_1d", "volume_change_5d", "volume_ratio_20d",
]
KEYS = ["Date", "ticker"]

def read_dates(path):
    df = pd.read_csv(path, parse_dates=["Date"])
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    df["ticker"] = df["ticker"].astype(str)
    return df

def main():
    train = read_dates(TRAIN_PATH)
    val = read_dates(VAL_PATH)
    labels = read_dates(LABEL_PATH)

    # Keep only outcome columns from the label source.
    outcomes = labels[KEYS + ["next_day_return"]].copy()
    train_outcomes = train[KEYS].merge(outcomes, on=KEYS, how="left", validate="one_to_one")
    if train_outcomes["next_day_return"].isna().any():
        raise ValueError("Some training rows have no matched next-day return.")

    # Transparent pilot definition: a material move is in the largest 10%
    # of absolute next-day returns observed in the training period.
    material_threshold = float(train_outcomes["next_day_return"].abs().quantile(0.90))

    val_outcomes = val.merge(outcomes, on=KEYS, how="left", validate="one_to_one")
    if val_outcomes["next_day_return"].isna().any():
        raise ValueError("Some validation rows have no matched next-day return.")

    model = joblib.load(MODEL_PATH)
    prob_up = model.predict_proba(val_outcomes[FEATURES])[:, 1]
    pred_up = (prob_up >= 0.5).astype(int)
    actual_up = val_outcomes["target_up"].astype(int).to_numpy()
    realized_return = val_outcomes["next_day_return"].astype(float).to_numpy()

    val_outcomes["predicted_probability_up"] = prob_up
    val_outcomes["predicted_up"] = pred_up
    val_outcomes["direction_wrong"] = (pred_up != actual_up)
    val_outcomes["material_move"] = (val_outcomes["next_day_return"].abs() >= material_threshold)
    val_outcomes["material_error"] = (
        val_outcomes["direction_wrong"] & val_outcomes["material_move"]
    ).astype(int)
    val_outcomes["confidence"] = pd.Series(prob_up).apply(lambda p: max(p, 1-p)).to_numpy()

    summary = {
        "method": "wrong direction AND absolute next-day return >= training 90th percentile",
        "threshold_source": "training split only",
        "absolute_return_threshold": material_threshold,
        "threshold_percent": material_threshold * 100,
        "training_rows_for_threshold": int(len(train_outcomes)),
        "validation_rows": int(len(val_outcomes)),
        "validation_direction_errors": int(val_outcomes["direction_wrong"].sum()),
        "validation_material_moves": int(val_outcomes["material_move"].sum()),
        "validation_material_errors": int(val_outcomes["material_error"].sum()),
        "material_error_rate": float(val_outcomes["material_error"].mean()),
        "warning": "Research pilot definition, not a validated financial-loss or trading-risk threshold. Test split not used."
    }

    # Summaries are descriptive, and small bins should be interpreted cautiously.
    by_conf = val_outcomes.groupby(
        pd.cut(val_outcomes["confidence"], [0.5, 0.55, 0.6, 0.7, 0.8, 1.000001],
               labels=["50-55%", "55-60%", "60-70%", "70-80%", "80%+"],
               include_lowest=True),
        observed=False
    ).agg(rows=("material_error", "size"),
          material_errors=("material_error", "sum"),
          material_error_rate=("material_error", "mean")).reset_index()
    by_vol = val_outcomes.groupby(
        pd.qcut(val_outcomes["volatility_20d"], q=4,
                labels=["Q1_low", "Q2", "Q3", "Q4_high"], duplicates="drop"),
        observed=False
    ).agg(rows=("material_error", "size"),
          material_errors=("material_error", "sum"),
          material_error_rate=("material_error", "mean")).reset_index()
    by_stock = val_outcomes.groupby("ticker").agg(
        rows=("material_error", "size"),
        material_errors=("material_error", "sum"),
        material_error_rate=("material_error", "mean")).reset_index()

    (OUT / "definition_and_summary.json").write_text(json.dumps(summary, indent=2))
    by_conf.to_csv(OUT / "material_errors_by_confidence.csv", index=False)
    by_vol.to_csv(OUT / "material_errors_by_volatility.csv", index=False)
    by_stock.to_csv(OUT / "material_errors_by_stock.csv", index=False)
    val_outcomes.to_csv(OUT / "validation_rows_with_failure_labels.csv", index=False)

    print("FINTRUST MATERIAL-ERROR LABELING")
    print("Validation analysis only; test split not loaded.")
    print(json.dumps(summary, indent=2))
    print("\\nMaterial errors by confidence:")
    print(by_conf.to_string(index=False))
    print("\\nMaterial errors by volatility:")
    print(by_vol.to_string(index=False))
    print("\\nMaterial errors by stock:")
    print(by_stock.to_string(index=False))
    print("\\nSaved to:", OUT)

if __name__ == "__main__":
    main()