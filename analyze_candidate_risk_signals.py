"""Evaluate candidate risk-ranking signals against independent material-error labels.

Validation-only diagnostic. Does not use test data, fit thresholds, or alter the
model. Ranking-based workload curves are descriptive, not a finalized policy.
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "reports" / "failure_labels" / "validation_rows_with_failure_labels.csv"
OUT = ROOT / "reports" / "candidate_signal_analysis"
OUT.mkdir(parents=True, exist_ok=True)

def summarize_ranking(df, score_name, score, budgets=(0.10, 0.20, 0.30)):
    work = df[["material_error"]].copy()
    work["score"] = score
    work = work.sort_values("score", ascending=False, kind="mergesort")
    total_n = len(work)
    total_failures = int(work["material_error"].sum())
    base_rate = total_failures / total_n if total_n else 0
    rows = []
    for budget in budgets:
        k = max(1, int(np.ceil(total_n * budget)))
        selected = work.head(k)
        caught = int(selected["material_error"].sum())
        recall = caught / total_failures if total_failures else np.nan
        precision = caught / k
        rows.append({
            "signal": score_name,
            "verification_budget_fraction": budget,
            "rows_selected": k,
            "material_errors_caught": caught,
            "material_error_recall": recall,
            "selected_error_rate_precision": precision,
            "overall_material_error_rate": base_rate,
            "lift_over_random_selection": precision / base_rate if base_rate else np.nan,
        })
    return rows

def main():
    df = pd.read_csv(DATA)
    # Signals use values available in the current-day feature row/model output.
    # High score means prioritize this row for further verification.
    signals = {
        "high_volatility": df["volatility_20d"].astype(float),
        "large_recent_daily_move": df["return_1d"].abs().astype(float),
        "low_model_confidence": 1.0 - df["confidence"].astype(float),
    }
    results = []
    for name, score in signals.items():
        results.extend(summarize_ranking(df, name, score))

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUT / "risk_signal_budget_comparison.csv", index=False)

    # A combined simple ranking: average percentile rank of the three signals.
    rank_scores = pd.DataFrame({
        name: score.rank(pct=True, method="average")
        for name, score in signals.items()
    })
    combined = rank_scores.mean(axis=1)
    combined_results = pd.DataFrame(
        summarize_ranking(df, "combined_equal_rank", combined)
    )
    combined_results.to_csv(OUT / "combined_signal_budget_comparison.csv", index=False)

    print("CANDIDATE SIGNAL / VERIFICATION-BUDGET DIAGNOSTIC")
    print("Validation labels only; test split not loaded.")
    print("This ranks cases for hypothetical verification; it does not prove a probe works.")
    print("\\nIndividual signals:")
    print(result_df.to_string(index=False))
    print("\\nCombined equal-rank signal:")
    print(combined_results.to_string(index=False))
    print("\\nSaved to:", OUT)

if __name__ == "__main__":
    main()
