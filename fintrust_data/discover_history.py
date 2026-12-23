
from pathlib import Path
import json
import re

from huggingface_hub import HfApi


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "tejhq"
REPORT_DIR = ROOT / "reports" / "day1"

REPO_ID = "tejhq/indian-markets"


def main():
    lock_path = RAW_DIR / "revision_lock.json"

    if not lock_path.exists():
        raise FileNotFoundError(
            "Revision lock not found. Run the downloader with --list first."
        )

    with lock_path.open("r", encoding="utf-8") as file:
        lock = json.load(file)

    revision = lock["revision"]

    print("Repository:", REPO_ID)
    print("Pinned revision:", revision)
    print("\nInspecting complete repository inventory...\n")

    api = HfApi()

    files = api.list_repo_files(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=revision
    )

    parquet_files = sorted(
        name for name in files
        if name.lower().endswith(".parquet")
    )

    # Identify likely daily price, adjusted price and action files.
    raw_candidates = []
    adjusted_candidates = []
    action_candidates = []
    universe_candidates = []

    for name in parquet_files:
        lower = name.lower()

        if "adjust" in lower:
            adjusted_candidates.append(name)
        elif "action" in lower:
            action_candidates.append(name)
        elif "universe" in lower:
            universe_candidates.append(name)
        elif (
            "nse" in lower
            and re.search(r"(19|20)\d{2}", lower)
        ):
            raw_candidates.append(name)

    results = {
        "repo_id": REPO_ID,
        "revision": revision,
        "total_repository_files": len(files),
        "total_parquet_files": len(parquet_files),
        "raw_price_candidates": raw_candidates,
        "adjusted_price_candidates": adjusted_candidates,
        "corporate_action_candidates": action_candidates,
        "universe_candidates": universe_candidates,
        "all_parquet_files": parquet_files
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "full_repository_inventory.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("TOTAL PARQUET FILES:", len(parquet_files))

    for label, items in [
        ("RAW PRICE CANDIDATES", raw_candidates),
        ("ADJUSTED PRICE CANDIDATES", adjusted_candidates),
        ("CORPORATE ACTION CANDIDATES", action_candidates),
        ("UNIVERSE CANDIDATES", universe_candidates)
    ]:
        print(f"\n{label} ({len(items)}):")
        for item in items:
            print(" ", item)

    print("\nFull inventory saved to:", output_path)


if __name__ == "__main__":
    main()
