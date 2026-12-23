"""Tie-aware candidate-signal evaluation with matched-budget random baselines.

Validation-only diagnostic. Does not load the test split, fit a model, or change
FinTrust's policy. Results are exploratory and should not be treated as proof.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "reports" / "failure_labels" / "validation_rows_with_failure_labels.csv"
OUT = ROOT / "reports" / "tie_aware_signal_check"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261207
N_RANDOM = 2000
BUDGETS = (0.10, 0.20, 0.30)

def choose_tie_aware(df, score, k, rng):
    """Choose top-k; randomize order within equal-score groups at cutoff."""
    scores = np.asarray(score, dtype=float)
    # Random keys break ties without imposing row/date/ticker order.
    random_keys = rng.random(len(scores))
    order = np.lexsort((random_keys, -scores))
    return order[:k]

def main():
    if not DATA.exists():
        raise FileNotFoundError(
            f"Could not find input file: {DATA}\n"
            "Make sure this script is placed in the FinTrust project root."
        )

    df = pd.read_csv(DATA)
    required = {"material_error", "ticker", "Date", "volatility_20d",
                "return_1d", "confidence"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input file is missing columns: {sorted(missing)}")

    df["material_error"] = df["material_error"].astype(int)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().any():
        raise ValueError("Some Date values could not be parsed.")

    signal_scores = {
        "high_volatility": df["volatility_20d"].astype(float).to_numpy(),
        "large_recent_daily_move": df["return_1d"].abs().astype(float).to_numpy(),
        "low_model_confidence": (1.0 - df["confidence"].astype(float)).to_numpy(),
    }
    rank_frame = pd.DataFrame({
        name: pd.Series(values).rank(pct=True, method="average").to_numpy()
        for name, values in signal_scores.items()
    })
    signal_scores["combined_equal_rank"] = rank_frame.mean(axis=1).to_numpy()

    n = len(df)
    total_errors = int(df["material_error"].sum())
    prevalence = total_errors / n if n else np.nan
    rng = np.random.default_rng(SEED)

    summary_rows = []
    random_rows = []
    concentration_rows = []

    for budget in BUDGETS:
        k = max(1, int(np.ceil(n * budget)))

        # Matched-budget random selection distribution, sampled without replacement.
        random_caught = np.empty(N_RANDOM, dtype=int)
        error_array = df["material_error"].to_numpy()
        for r in range(N_RANDOM):
            selected_random = rng.choice(n, size=k, replace=False)
            random_caught[r] = int(error_array[selected_random].sum())

        random_mean = float(random_caught.mean())
        random_low, random_high = np.percentile(random_caught, [2.5, 97.5])

        random_rows.append({
            "budget_fraction": budget,
            "rows_selected": k,
            "random_mean_errors_caught": random_mean,
            "random_95pct_low": random_low,
            "random_95pct_high": random_high,
            "random_mean_recall": random_mean / total_errors if total_errors else np.nan,
            "overall_material_error_rate": prevalence,
            "random_trials": N_RANDOM,
        })

        for name, score in signal_scores.items():
            selected = choose_tie_aware(df, score, k, rng)
            caught = int(error_array[selected].sum())
            precision = caught / k
            recall = caught / total_errors if total_errors else np.nan
            lift = precision / prevalence if prevalence else np.nan

            summary_rows.append({
                "signal": name,
                "budget_fraction": budget,
                "rows_selected": k,
                "errors_caught": caught,
                "error_recall": recall,
                "selected_error_rate": precision,
                "random_expected_errors_caught": random_mean,
                "random_95pct_caught_low": random_low,
                "random_95pct_caught_high": random_high,
                "lift_over_random": lift,
                "seed": SEED,
            })

            selected_df = df.iloc[selected].copy()
            selected_df["signal"] = name
            selected_df["budget_fraction"] = budget
            selected_df["year"] = selected_df["Date"].dt.year
            selected_df["year_month"] = selected_df["Date"].dt.to_period("M").astype(str)

            by_stock = selected_df.groupby("ticker", dropna=False).agg(
                selected_rows=("material_error", "size"),
                errors_caught=("material_error", "sum")
            ).reset_index()
            by_stock["signal"] = name
            by_stock["budget_fraction"] = budget
            by_stock["group_type"] = "ticker"
            by_stock["group"] = by_stock["ticker"].astype(str)
            concentration_rows.append(by_stock[[
                "signal", "budget_fraction", "group_type", "group",
                "selected_rows", "errors_caught"
            ]])

            by_year = selected_df.groupby("year", dropna=False).agg(
                selected_rows=("material_error", "size"),
                errors_caught=("material_error", "sum")
            ).reset_index()
            by_year["signal"] = name
            by_year["budget_fraction"] = budget
            by_year["group_type"] = "year"
            by_year["group"] = by_year["year"].astype(str)
            concentration_rows.append(by_year[[
                "signal", "budget_fraction", "group_type", "group",
                "selected_rows", "errors_caught"
            ]])

    summary = pd.DataFrame(summary_rows)
    random_baseline = pd.DataFrame(random_rows)
    concentration = pd.concat(concentration_rows, ignore_index=True)

    summary.to_csv(OUT / "tie_aware_signal_vs_random.csv", index=False)
    random_baseline.to_csv(OUT / "matched_budget_random_baseline.csv", index=False)
    concentration.to_csv(OUT / "selected_cases_by_stock_and_year.csv", index=False)

    print("TIE-AWARE SIGNAL CHECK — VALIDATION ONLY")
    print(f"Rows: {n:,} | Material errors: {total_errors} | Prevalence: {prevalence:.2%}")
    print(f"Random baseline: {N_RANDOM:,} matched-budget samples per budget")
    print("Selection ties are randomly broken with a fixed seed.")
    print("\\nSignal results (compare errors_caught to random expected and interval):")
    print(summary.to_string(index=False))
    print("\\nMatched-budget random baseline:")
    print(random_baseline.to_string(index=False))
    print("\\nSaved detailed selection concentration by ticker/year.")
    print("Output folder:", OUT)
    print("\\nInterpret cautiously: small failure count; exploratory ranking only.")

if __name__ == "__main__":
    main()
